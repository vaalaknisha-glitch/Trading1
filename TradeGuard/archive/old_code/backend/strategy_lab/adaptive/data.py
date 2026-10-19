from datetime import datetime,timedelta,timezone
from pathlib import Path
import hashlib
import polars as pl
from backend.market.models import Candle
from ..models import MINUTES

CACHES=[Path(p) for p in ('data/strategy_lab/dynamic_search/9e_b/candles','data/strategy_lab/train_9b/candles','data/shadow_research/validation_period2/candles')]

class History:
    def __init__(self):
        self.frames={}; self.coverage={}; self.hashes={}
        for tf,minutes in MINUTES.items():
            frames=[]
            for root in CACHES:
                p=root/'symbol=ADAUSDT'/f'interval={minutes}.parquet'
                self.hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest(); frames.append(pl.read_parquet(p))
            f=pl.concat(frames,how='diagonal_relaxed').unique().sort('timestamp')
            if f['timestamp'].n_unique()!=f.height: raise ValueError('Conflicting cache duplicates '+tf)
            provisional=f.filter(~pl.col('confirmed'))['timestamp'].to_list()
            f=f.filter(pl.col('confirmed'))
            times=f['timestamp'].to_list(); step=timedelta(minutes=minutes)
            if any(b-a!=step for a,b in zip(times,times[1:])): raise ValueError('Non-contiguous history '+tf)
            if any(t<=times[-1] for t in provisional): raise ValueError('Interior unconfirmed cache')
            self.frames[tf]=f
            self.coverage[tf]=dict(first_open=times[0].isoformat(),last_close=(times[-1]+step).isoformat(),rows=f.height,coverage_percent=100,largest_gap_seconds=0,excluded_provisional_tail=[t.isoformat() for t in provisional])
        self.start=max(f['timestamp'].min()+timedelta(minutes=MINUTES[tf]*250) for tf,f in self.frames.items())
        self.end=self.frames['1m']['timestamp'].max()+timedelta(minutes=1)

    def slice(self,start,end,strict=False):
        result={}
        for tf,minutes in MINUTES.items():
            step=timedelta(minutes=minutes)
            begin=datetime.fromtimestamp(int(start.timestamp())//(minutes*60)*(minutes*60),timezone.utc)-250*step
            f=self.frames[tf]; close=pl.col('timestamp')+pl.duration(minutes=minutes)
            predicate=close<end if strict else close<=end
            part=f.filter((pl.col('timestamp')>=begin)&predicate)
            if not part.height or part['timestamp'].min()!=begin: raise ValueError('Warmup unavailable '+tf)
            result[tf]=[Candle.model_validate(r) for r in part.iter_rows(named=True)]
        return result
