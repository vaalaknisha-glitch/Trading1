import hashlib
import json
from pathlib import Path
from statistics import mean, median, pvariance
from ..dynamic.models import StrategyV2
from ..dynamic_search.space import genome_hash, COSTS
from ..dynamic_search.evaluate import reprice, summarize
from ..evaluator import metrics
from backend.market.models import utc_datetime

SOURCE=Path('data/strategy_lab/dynamic_search/9e_b')
ROOT=Path('data/strategy_lab/dynamic_validation/9e_c')
HASHES=dict(A='c1b726570bd48d2a5c0d0295daee6eae6fcfd7275fb48197404d8850ce48a8ea',
 B='e58854a7cc04cac2f437849acd9e8de71eb892ac94e49045a65297a517b3193c',
 C='b94e75bb74c234292eb72731d803a0582117258b84a54586da892082c952de79',
 D='422f99cb586a4872cd691a04cdf1ebd354d2e31daec44c8d914bf614ad502309')
PERIODS={5:('2026-02-24T00:20:00Z','2026-05-25T00:20:00Z'),6:('2026-05-25T00:20:00Z','2026-07-24T00:20:00Z'),7:('2026-07-24T00:20:00Z','2026-09-22T00:20:00Z')}
LABEL='SECONDARY HISTORICAL CHECK'

def load_candidates(source=SOURCE):
    details=json.loads((source/'candidate_details.json').read_text())
    shortlist=json.loads((source/'shortlist.json').read_text())['candidates']
    detail={r['hash']:r['strategy'] for r in details}; short={r['hash']:r['strategy'] for r in shortlist}
    if set(detail)!=set(HASHES.values()) or set(short)!=set(detail): raise ValueError('Exact four candidates required')
    output={}
    for name,h in HASHES.items():
        if detail[h]!=short[h]: raise ValueError('Candidate definitions differ')
        s=StrategyV2.model_validate(detail[h])
        if genome_hash(s)!=h: raise ValueError('Canonical genome mismatch')
        if s.execution_policy!=COSTS['MAKER_STRESS']: raise ValueError('Frozen costs changed')
        output[name]=s
    return output

def ordered(rows):
    result=sorted(rows,key=lambda r:r['period'])
    if [r['period'] for r in result]!=list(range(1,8)): raise ValueError('Require seven unique chronological periods')
    return result

def flags(maker,taker):
    complete=len(maker)==len(taker)==7 and all(x is not None for x in maker+taker)
    result={f'{n}_POSITIVE_{k}_OF_7':sum(x is not None and x>0 for x in seq)>=k if complete else None
        for n,seq in [('MAKER',maker),('TAKER',taker)] for k in (5,6,7)}
    result['NO_LARGE_FAILURE']=all(x>-.15 for x in maker) if complete else None
    return result

def behavior(raw,s):
    closed=raw['closed_trades']; positions=closed+([raw['open_position']] if raw['open_position'] else [])
    avg=lambda xs:mean(xs) if xs else None
    freq=lambda fn:avg([float(fn(p)) for p in positions])
    return dict(position_count=len(positions),closed_count=len(closed),open_count=int(raw['open_position'] is not None),
        average_initial_risk_percent=avg([p['initial_risk_percent'] for p in positions]),
        average_initial_risk_ATR=avg([p['initial_risk_atr_ratio'] for p in positions if p['initial_risk_atr_ratio'] is not None]),
        average_holding_seconds=avg([reprice(p,s.direction,COSTS['MAKER_STRESS'])['duration_seconds'] for p in closed]),
        partial_exit_frequency=freq(lambda p:bool(p['partial_rules_triggered'])),
        trailing_activation_frequency=freq(lambda p:p['trailing_active']),BE_activation_frequency=freq(lambda p:p['break_even_active']),
        time_exit_frequency=freq(lambda p:any(e['kind']=='TIME_EXIT' for e in p['exit_events'])),
        estimated_cost_R={n:avg([reprice(p,s.direction,c)['estimated_cost_R'] for p in positions]) for n,c in COSTS.items()},
        frequency_denominator='all opened positions; holding duration uses closed positions')

def compact(raw,s,period):
    summary=summarize(raw,s); summary.pop('planned_trades')
    days=(utc_datetime(raw['end'])-utc_datetime(raw['start'])).total_seconds()/86400
    flows={n:[reprice(p,s.direction,c)|dict(exit_at=p['exit_events'][-1]['timestamp']) for p in raw['closed_trades']] for n,c in COSTS.items()}
    return dict(period=period,start=raw['start'],end=raw['end'],summary=summary,behavior=behavior(raw,s),closed_flows=flows,
        trades_per_day=len(raw['closed_trades'])/days,status='COMPLETE',label=LABEL if period>=5 else 'ORIGINAL 9E-B FORWARD')

def combined(rows):
    rows=ordered(rows); result={}
    for name in ('MAKER_STRESS','TAKER_STRESS','GROSS'):
        seq=[r['summary']['scenarios'][name]['net_expectancy_R'] for r in rows]
        known=[x for x in seq if x is not None]
        trades=[t for r in rows for t in r.get('closed_flows',{}).get(name,[])]
        have_all=all('closed_flows' in r for r in rows)
        m=metrics(sorted(trades,key=lambda t:t['exit_at'])) if have_all else None
        result[name]=dict(expectancy_sequence=seq,positive_period_count=sum(x>0 for x in known),negative_period_count=sum(x<0 for x in known),
            median_period_expectancy=median(known) if known else None,worst_period_expectancy=min(known) if known else None,
            best_period_expectancy=max(known) if known else None,dispersion=pvariance(known) if known else None,
            total_trades=sum(r['summary']['scenarios'][name]['trades'] for r in rows),chronological=m,
            chronological_quality='EXACT_CLOSED_TRADE_SEQUENCE' if have_all else 'UNAVAILABLE_MISSING_ORIGINAL_TRADE_SEQUENCE')
    result['flags']=flags(result['MAKER_STRESS']['expectancy_sequence'],result['TAKER_STRESS']['expectancy_sequence'])
    return result
