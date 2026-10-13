"""Explicit, potentially expensive CLI. Never invoked by the dashboard."""
import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from backend.market.historical import download_historical
from backend.market.models import Candle, utc_datetime
from backend.market.rest import BybitRESTClient
from backend.market.storage import ParquetCandleStore
from backend.patterns.config import Phase5Config
from .coverage import audit
from .engine import Replay, ReplayConfig


async def main(args):
    phase5=Phase5Config.load();root=Path(args.output)
    cache=ParquetCandleStore(root/'candles')
    intervals=sorted({args.setup,args.entry,phase5.macro_interval,phase5.primary_interval,phase5.execution_interval},key=int)
    async with BybitRESTClient() as client:
        if args.end:end=utc_datetime(args.end)
        else:
            now=datetime.now(timezone.utc)
            latest=await client.get_klines(args.symbol,args.entry,limit=3)
            closed=[c.timestamp+timedelta(minutes=int(args.entry)) for c in latest
                    if c.timestamp+timedelta(minutes=int(args.entry))<=now]
            if not closed:raise ValueError('No closed entry candles')
            end=max(closed)
        start=utc_datetime(args.start) if args.start else end-timedelta(days=args.days)
        cfg=ReplayConfig(symbol=args.symbol,start=start,end=end,setup=args.setup,entry=args.entry)
        candles={};candle_audit={};blockers=[]
        for interval in intervals:
            seconds=int(interval)*60
            begin=datetime.fromtimestamp(int(start.timestamp())//seconds*seconds,timezone.utc)-timedelta(seconds=seconds*phase5.min_history)
            if not args.offline:
                print(f'Download {args.symbol} {interval}m ({begin.isoformat()} .. {end.isoformat()})',flush=True)
                await download_historical([args.symbol],[interval],store=cache,start=begin,end=end,client=client)
            df=cache.read(args.symbol,interval)
            rows=[Candle.model_validate(r) for r in df.to_dicts()] if not df.is_empty() else []
            rows=[c for c in rows if begin<=c.timestamp and c.timestamp+timedelta(seconds=seconds)<=end and c.confirmed]
            candles[interval]=rows
            # Every requested closed candle, not just the endpoints, must exist.
            expected={datetime.fromtimestamp(t,timezone.utc) for t in range(int(begin.timestamp()),int(end.timestamp())-seconds+1,seconds)}
            actual={c.timestamp for c in rows};missing=expected-actual
            window=[c for c in rows if start<c.timestamp+timedelta(seconds=seconds)<=end]
            candle_audit[interval]=dict(classification='AVAILABLE_POINT_IN_TIME' if not missing else 'PARTIAL_POINT_IN_TIME',
                candles=len(window),warmup=len(rows)-len(window),missing_including_warmup=len(missing),
                first=rows[0].timestamp.isoformat() if rows else None,last_close=(rows[-1].timestamp+timedelta(seconds=seconds)).isoformat() if rows else None)
            if missing:blockers.append(f'{interval}m: {len(missing)} missing candles including warmup')
        coverage={'ohlcv':candle_audit,'sources':audit(args.evidence,args.symbol,start,end),
                  'indicators':'DERIVED_POINT_IN_TIME','structure':'REPLAYED_POINT_IN_TIME',
                  'volume_profile':'CANDLE_APPROXIMATION_POINT_IN_TIME'}
        if blockers:
            report={'requested':cfg.model_dump(mode='json'),'coverage':coverage,'blockers':blockers}
            root.mkdir(parents=True,exist_ok=True)
            (root/'coverage-blocked.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            raise ValueError('Requested range NOT shortened: '+'; '.join(blockers))
    evidence=()
    if args.historical_cache:
        from .historical import load_evidence
        evidence, imported = load_evidence(args.historical_cache,args.symbol,start,end,args.entry)
        coverage['imported_historical']=imported
    replay=Replay(cfg,candles,root=root,phase5=phase5,coverage=coverage,evidence=evidence)
    summary=replay.run(lambda percent,n,total,elapsed:print(f'{percent}% · {n}/{total} candles · {elapsed}s',flush=True))
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved:',replay.store.directory/'summary.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--symbol',default='ADAUSDT')
    window=parser.add_mutually_exclusive_group();window.add_argument('--start');window.add_argument('--days',type=int,default=60)
    parser.add_argument('--end');parser.add_argument('--setup',default='15');parser.add_argument('--entry',default='5')
    parser.add_argument('--output',default='data/shadow_replay')
    parser.add_argument('--evidence',default='data/market/evidence/phase4.sqlite')
    parser.add_argument('--offline',action='store_true',help='Use replay candle cache; end must be explicit to avoid latest-candle discovery')
    parser.add_argument('--historical-cache',help='Explicit isolated 8D-A2 cache; never live evidence')
    args=parser.parse_args()
    if args.offline and not args.end:parser.error('--offline requires --end')
    asyncio.run(main(args))
