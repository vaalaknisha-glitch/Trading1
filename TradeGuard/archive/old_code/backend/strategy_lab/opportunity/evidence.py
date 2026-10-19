"""Read only previously validated public historical caches; no live/network fallback."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import polars as pl

ROOTS=[Path('data/shadow_replay_8da2/evidence'),Path('data/shadow_research/validation_period2/evidence')]


def stamp(value):return int(datetime.fromisoformat(value).timestamp())


class Evidence:
    def __init__(self,roots=ROOTS):
        self.oi={};self.flow={};self.hashes={}
        def read(p):
            raw=p.read_bytes();self.hashes[str(p)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
        for root in roots:
            if not root.exists():continue
            assert read(root/'request.json')['symbol']=='ADAUSDT'
            for row in read(root/'oi.json'):
                t=stamp(row['timestamp']);v=row['value']
                if t in self.oi and self.oi[t]!=v:raise ValueError('Conflicting historical OI')
                self.oi[t]=v
            for path in sorted((root/'minutes').glob('*.json')):
                day=read(path);assert day['symbol']=='ADAUSDT' and day['extracted']>0 and day['sha256']
                start=stamp(day['date']+'T00:00:00+00:00');buckets={stamp(b['timestamp']):b for b in day['buckets']}
                assert len(buckets)==len(day['buckets']) and all(start<=t<start+86400 for t in buckets)
                cvd=0.;delta=0.;buy=0.;sell=0.;count=0
                for i in range(1440):
                    t=start+i*60;b=buckets.get(t)
                    # A fully validated day partition permits genuinely empty minutes.
                    if b:
                        delta+=b['delta'];cvd+=b['delta'];buy+=b['buy_volume'];sell+=b['sell_volume'];count+=b['trade_count']
                    if (i+1)%5==0:
                        value=(delta,cvd,buy,sell,count,start)
                        if t+60 in self.flow and self.flow[t+60]!=value:raise ValueError('Conflicting archive aggregates')
                        self.flow[t+60]=value;delta=buy=sell=0.;count=0

    def at(self,at):
        t=int(at.timestamp());oi=self.oi.get(t);previous=self.oi.get(t-300);flow=self.flow.get(t)
        return dict(f_oi=oi,f_oi_change_5m=oi-previous if oi is not None and previous is not None else None,
            f_delta_5m=flow[0] if flow else None,f_cvd_utc_day=flow[1] if flow else None,
            f_buy_volume_5m=flow[2] if flow else None,f_sell_volume_5m=flow[3] if flow else None,
            f_trade_count_5m=flow[4] if flow else None,
            f_cvd_session_start=datetime.fromtimestamp(flow[5],timezone.utc) if flow else None,
            q_oi='HISTORICAL_EVENT_TIME' if oi is not None else 'UNAVAILABLE',
            q_orderflow='HISTORICAL_CLOSED_MINUTES' if flow else 'UNAVAILABLE',
            q_cvd='COMPLETE_UTC_DAY_TO_TIMESTAMP' if flow else 'UNAVAILABLE',
            q_orderbook='UNAVAILABLE',q_liquidations='UNAVAILABLE')

    def frame(self,times):return pl.DataFrame([self.at(t) for t in times],infer_schema_length=None)
