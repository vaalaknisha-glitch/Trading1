"""Offline-only CLI: no network discovery, account service or live cache writes."""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from backend.market.models import Candle, utc_datetime
from backend.market.storage import ParquetCandleStore
from backend.patterns.config import Phase5Config
from backend.shadow.replay.engine import ReplayConfig
from backend.shadow.replay.historical import load_evidence
from .engine import ResearchReplay


def load_candles(path, config, phase5):
    store=ParquetCandleStore(path); candles={}; coverage={}
    for interval in sorted({config.setup,config.entry,phase5.macro_interval,phase5.primary_interval,phase5.execution_interval},key=int):
        seconds=int(interval)*60
        begin=int(config.start.timestamp())//seconds*seconds-phase5.min_history*seconds
        expected=set(range(begin,int(config.end.timestamp())-seconds+1,seconds))
        rows=[Candle.model_validate(r) for r in store.read(config.symbol,interval).to_dicts()]
        rows=[c for c in rows if c.confirmed and begin<=c.timestamp.timestamp() and c.timestamp.timestamp()+seconds<=config.end.timestamp()]
        if expected!={int(c.timestamp.timestamp()) for c in rows}:raise ValueError('Incomplete candle cache: '+interval)
        candles[interval]=rows
        coverage[interval]=dict(candles=len(rows),warmup=sum(c.timestamp.timestamp()+seconds<=config.start.timestamp() for c in rows),missing=0)
    return candles,coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',required=True);p.add_argument('--end',required=True)
    p.add_argument('--symbol',default='ADAUSDT');p.add_argument('--setup',default='15');p.add_argument('--entry',default='5')
    p.add_argument('--candles',default='data/shadow_replay_60d/candles')
    p.add_argument('--evidence',default='data/shadow_replay_8da2/evidence')
    p.add_argument('--output',default='data/shadow_research/full')
    a=p.parse_args(); config=ReplayConfig(symbol=a.symbol,start=utc_datetime(a.start),end=utc_datetime(a.end),setup=a.setup,entry=a.entry)
    phase5=Phase5Config.load(); candles,coverage=load_candles(a.candles,config,phase5)
    print('Loading isolated historical evidence...',flush=True)
    evidence,audit=load_evidence(a.evidence,a.symbol,config.start,config.end,a.entry)
    replay=ResearchReplay(config,candles,root=a.output,phase5=phase5,evidence=evidence,coverage=dict(ohlcv=coverage,historical=audit))
    summary=replay.run(lambda pct,*_:print(f'{pct}%',flush=True))
    print(json.dumps(dict(profile=summary['profile'],funnel=summary['funnel'],performance=summary['performance'],
        deterministic_hash=summary['deterministic_hash'],summary=str(replay.store.directory/'summary.json')),indent=2),flush=True)


if __name__=='__main__':main()
