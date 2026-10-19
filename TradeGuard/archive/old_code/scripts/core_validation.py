"""8E-A orchestration/comparison only. Frozen strategy modules are never edited."""
import asyncio
import hashlib
import json
import shutil
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from backend.market.historical import download_historical
from backend.market.rest import BybitRESTClient
from backend.market.storage import ParquetCandleStore
from backend.derivatives.models import Observation
from backend.patterns.config import Phase5Config
from backend.shadow.replay.engine import code_digest, ReplayConfig
from backend.shadow.replay.historical import fetch_series, import_cache, grid_coverage, write_json, size_guard
from backend.shadow.research.__main__ import load_candles
from backend.shadow.research.analytics import metrics

ROOT=Path('data/shadow_research/validation_period2')
START=datetime(2026,5,25,0,20,tzinfo=timezone.utc)
END=datetime(2026,7,24,0,20,tzinfo=timezone.utc)
P1=Path('data/shadow_research/full/runs/e0da2b8c77d8496dfd45a894')


def verify_baseline(root=ROOT):
    manifest=json.loads((root/'baseline.json').read_text())
    content={k:v for k,v in manifest.items() if k!='baseline_fingerprint'}
    assert hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()==manifest['baseline_fingerprint']
    assert code_digest()==manifest['code_version']
    assert Phase5Config.load().model_dump(mode='json')==manifest['config']
    for path,digest in (manifest['code_hashes']|manifest['protected_hashes']).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    assert hashlib.sha256(Path(manifest['period1_summary']).read_bytes()).hexdigest()==manifest['period1_summary_sha256']
    return manifest


def assert_run_baseline(summary,manifest):
    assert summary['profile']==manifest['profile']
    assert summary['code_version']==manifest['code_version']
    assert summary['config']==manifest['config']
    return manifest['baseline_fingerprint']


async def prepare():
    verify_baseline(); cache=ROOT/'evidence';cache.mkdir(parents=True,exist_ok=True)
    write_json(cache/'request.json',dict(symbol='ADAUSDT',start=START.isoformat(),end=END.isoformat()))
    async with BybitRESTClient(rate_limit_interval=.1) as client:
        for source in ('oi','ratio','funding_settlement'):
            path=cache/(source+'.json')
            if not path.exists():write_json(path,await fetch_series(client,source,'ADAUSDT',START-timedelta(days=1),END))
    coverage={source:grid_coverage([Observation.model_validate(r) for r in json.loads((cache/(source+'.json')).read_text())],
        START,END,28800 if source=='funding_settlement' else 300) for source in ('oi','ratio','funding_settlement')}
    write_json(ROOT/'coverage-preflight.json',coverage)
    if any(coverage[k]['coverage_percent']!=100 for k in ('oi','ratio')):
        print('BLOCKED: required OI/ratio gaps',coverage,flush=True);return
    print('OI/ratio required grids complete',flush=True)
    inventory_path=ROOT/'archive-inventory.json'
    if not inventory_path.exists():
        previous=json.loads(Path('data/shadow_replay_8da2/archive-inventory.json').read_text())
        existing={x['date']:x for x in previous['trades']}
        async with httpx.AsyncClient(timeout=60) as client:
            listing=(await client.get('https://public.bybit.com/trading/ADAUSDT/')).text
            sem=asyncio.Semaphore(4)
            async def inspect(day):
                date=day.date().isoformat()
                if date in existing:return existing[date]
                name=f'ADAUSDT{date}.csv.gz';url=f'https://public.bybit.com/trading/ADAUSDT/{name}'
                if name not in listing:return dict(date=date,url=url,available=False)
                async with sem:
                    head=await client.head(url);head.raise_for_status();length=int(head.headers['content-length'])
                    tail=await client.get(url,headers={'Range':f'bytes={length-4}-{length-1}'})
                    if tail.status_code!=206 or len(tail.content)!=4:raise ValueError('Range not honored')
                    return dict(date=date,url=url,available=True,compressed=length,extracted=struct.unpack('<I',tail.content)[0])
            days=[START.replace(hour=0,minute=0)+timedelta(days=n) for n in range((END.date()-START.date()).days+1)]
            inventory=await asyncio.gather(*(inspect(d) for d in days))
        write_json(inventory_path,dict(trades=inventory,compressed=sum(x.get('compressed',0) for x in inventory),extracted=sum(x.get('extracted',0) for x in inventory)))
    inventory=json.loads(inventory_path.read_text())['trades'];size_guard(inventory)
    if not all(x['available'] for x in inventory):
        coverage['missing_trade_dates']=[x['date'] for x in inventory if not x['available']]
        write_json(ROOT/'coverage-preflight.json',coverage);print('BLOCKED: missing trade partitions',flush=True);return
    for item in inventory:
        # Reuse July 24 partition from period #1 without another network download.
        for relative in [Path(item['date']+'.csv.gz'),Path('minutes')/(item['date']+'.json')]:
            source=Path('data/shadow_replay_8da2/evidence')/relative;target=cache/relative
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    async def candles():
        target=ROOT/'candles'
        if not target.exists():shutil.copytree('data/shadow_replay_60d/candles',target)
        store=ParquetCandleStore(target)
        async with BybitRESTClient(rate_limit_interval=.1) as client:
            for interval in ('1','5','15','60','240'):
                seconds=int(interval)*60
                begin=datetime.fromtimestamp(int(START.timestamp())//seconds*seconds-200*seconds,timezone.utc)
                await download_historical(['ADAUSDT'],[interval],store=store,start=begin,end=END,client=client)
                print('OHLCV cached',interval,flush=True)
    await asyncio.gather(import_cache(cache,'ADAUSDT',START,END,inventory),candles())
    _,candle_coverage=load_candles(ROOT/'candles',ReplayConfig(symbol='ADAUSDT',start=START,end=END),Phase5Config.load())
    # Partition coverage is separate from per-decision eligibility; the original
    # freshness/CVD-horizon contract may still reject some covered timestamps.
    coverage['ohlcv']=candle_coverage
    coverage['trades']=dict(coverage_percent=100,missing_dates=[],partitions=len(inventory),largest_gap_seconds=0)
    coverage['full_run_admissible']=True
    write_json(ROOT/'coverage-preflight.json',coverage);verify_baseline()
    print('FULL RANGE PRECHECK PASSED',flush=True)


def comparison(a,b,positions_a,positions_b):
    def period(summary):
        start=datetime.fromisoformat(summary['requested']['start'].replace('Z','+00:00'))
        end=datetime.fromisoformat(summary['requested']['end'].replace('Z','+00:00'))
        days=(end-start).total_seconds()/86400
        f=summary['funnel'];return dict(performance=summary['performance'],funnel=f,days=days,
            closed_trades_per_day=summary['performance']['trades']/days,long_short=summary['segments']['direction'],
            funnel_conversion=dict(actionable_per_decision=f['research_actionable']/f['decision_snapshots'] if f['decision_snapshots'] else None,
                valid_per_plan=f['plans_valid']/(f['plans_valid']+f['plans_invalid']+f['plans_incomplete']) if f['plans_valid']+f['plans_invalid']+f['plans_incomplete'] else None,
                opened_per_signal=f['positions_opened']/f['signals'] if f['signals'] else None),excursions=summary['excursions'])
    first,second=period(a),period(b);combined=metrics(positions_a+positions_b)
    rows=positions_a+positions_b
    combined_funnel={k:a['funnel'][k]+b['funnel'][k] for k in a['funnel'] if k!='exits'}
    combined_funnel['exits']={k:a['funnel'].get('exits',{}).get(k,0)+b['funnel'].get('exits',{}).get(k,0) for k in ('TP1','STOP','STOP_AMBIGUOUS')}
    return dict(profile='HISTORICAL_CORE_V1',label='RESEARCH ONLY — NOT CURRENT LIVE TRADEGUARD',
        period1=first,period2=second,combined=dict(performance=combined,days=first['days']+second['days'],
            funnel=combined_funnel,shared_signal_ids=len({p['signal_id'] for p in positions_a}&{p['signal_id'] for p in positions_b}),
            closed_trades_per_day=combined['trades']/(first['days']+second['days']),
            long_short={side:metrics([p for p in rows if p['direction']==side]) for side in ('LONG','SHORT')},
            losing_MFE={str(t):sum(p['status']=='CLOSED' and p['pnl_r'] is not None and p['pnl_r']<0 and p['mfe']>=t for p in rows) for t in (.25,.5,1.)}),
        stability=dict(expectancy_R_difference=b['performance']['expectancy_R']-a['performance']['expectancy_R'] if a['performance']['expectancy_R'] is not None and b['performance']['expectancy_R'] is not None else None,
            win_rate_percentage_point_difference=b['performance']['win_rate']-a['performance']['win_rate'] if a['performance']['win_rate'] is not None and b['performance']['win_rate'] is not None else None,
            closed_trades_per_day_difference=second['closed_trades_per_day']-first['closed_trades_per_day']),
        bootstrap='Skipped: small dependent/overlapping trade observations; report sample sizes without assuming independent trades.',
        limitations=['Two separate frozen runs, not continuous 120-day position management; OPEN positions excluded from CLOSED statistics.',
            'No fees, slippage or funding cash flows. OHLC conservative exits and excursions.',
            'Historical Core V1 is not equivalent to the current live TradeGuard strategy.'])


def finalize(run):
    manifest=verify_baseline();run=Path(run)
    a=json.loads((P1/'summary.json').read_text());b=json.loads((run/'summary.json').read_text())
    assert_run_baseline(a,manifest);assert_run_baseline(b,manifest)
    assert b['requested']['start']=='2026-05-25T00:20:00Z' and b['requested']['end']=='2026-07-24T00:20:00Z'
    assert b['funnel']['decision_snapshots']==17280
    first=json.loads((P1/'positions.json').read_text());second=json.loads((run/'positions.json').read_text())
    result=comparison(a,b,first,second)
    result['baseline_fingerprint']=manifest['baseline_fingerprint']
    result['period1']['baseline_fingerprint']=assert_run_baseline(a,manifest)
    result['period2']['baseline_fingerprint']=assert_run_baseline(b,manifest)
    result['period1']['summary']=str(P1/'summary.json');result['period2']['summary']=str(run/'summary.json')
    write_json(ROOT/'comparison.json',result)
    def table(rows):
        return '\n'.join(['| Metric | Value |','|---|---:|']+[f'| {k} | {v:.6f} |' if isinstance(v,float) else f'| {k} | {v} |' for k,v in rows])
    warning='HISTORICAL_CORE_V1 — RESEARCH ONLY — NOT CURRENT LIVE TRADEGUARD.\n\nHistorical Core V1 is not equivalent to the current live TradeGuard strategy.'
    parts=['# Period #2 — ADAUSDT',warning,'2026-05-25 00:20 → 2026-07-24 00:20 UTC; 15m / 5m. Same frozen baseline: `'+manifest['baseline_fingerprint']+'`. Exactly one full replay; no tuning.',
        '## Funnel',table([(k,v) for k,v in b['funnel'].items() if k!='exits']+list(b['funnel']['exits'].items())),
        '## Closed performance (R)',table(list(b['performance'].items())),
        '## Coverage',f"CORE_COMPLETE: {b['core_complete']}; CORE_INCOMPLETE: {b['core_incomplete']}. Evidence preflight: coverage-preflight.json. CORE_COMPLETE is not live fidelity."]
    for group,values in b['segments'].items():
        lines=['| Segment | Count | Win rate % | Average R | Expectancy R |','|---|---:|---:|---:|---:|']
        for key,v in sorted(values.items()):
            lines.append(f"| {key} | {v['count']} | {v['win_rate']:.2f} | {v['average_R']:.6f} | {v['expectancy_R']:.6f} |" if v['count'] else f'| {key} | 0 | — | — | — |')
        parts+=['## '+group,'\n'.join(lines)]
    parts+=['## MFE / MAE',table([(f'Losing MFE >= {k}R',v) for k,v in b['excursions']['losers_reached_MFE_R'].items()]),json.dumps(b['excursions']['winning_MAE_R'],ensure_ascii=False),
        '## Limitations','\n'.join('- '+x for x in result['limitations']),
        'Exchange event-time reconstructed availability, not recorded arrival latency. No live book/walls, current funding, liquidations or non-reconstructable live-session flow. Settlement is context only. Conservative OHLC excursions can understate exit-bar MFE. One symbol; overlapping/dependent trades; descriptive segments are not filters.']
    (run/'report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    rows=['| Metric | Period #1 | Period #2 | Combined |','|---|---:|---:|---:|']
    for key in ('trades','wins','losses','win_rate','total_R','average_R','median_R','expectancy_R','profit_factor_R','average_MFE_R','median_MFE_R','average_MAE_R','median_MAE_R','max_consecutive_losses','max_consecutive_wins'):
        values=[a['performance'][key],b['performance'][key],result['combined']['performance'][key]]
        rows.append('| '+key+' | '+' | '.join(f'{v:.6f}' if isinstance(v,float) else str(v) for v in values)+' |')
    report=['# Frozen Core period comparison',warning,'Period #1: 2026-07-24 → 2026-09-22. Period #2: 2026-05-25 → 2026-07-24. All boundaries 00:20 UTC.',
        'Baseline: `'+manifest['baseline_fingerprint']+'`. Same code/config/planner/simulator; no threshold changes.','\n'.join(rows),
        '## Stability: period #2 minus period #1',table(list(result['stability'].items())),
        '## Trade frequency and funnel conversion',json.dumps({k:{x:result[k][x] for x in ('closed_trades_per_day','funnel_conversion','long_short')} for k in ('period1','period2')},indent=2),
        '## Combined 120-day descriptive totals',json.dumps(result['combined'],indent=2),
        '## Losing MFE',json.dumps({k:result[k]['excursions']['losers_reached_MFE_R'] for k in ('period1','period2')},indent=2),
        '## Limitations',result['bootstrap'],'\n'.join('- '+x for x in result['limitations']),
        'The two full periods are retained regardless of performance. No better-period selection, hour/regime/pattern filtering, optimization or claims of statistical equivalence.']
    (ROOT/'comparison.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':asyncio.run(prepare())
