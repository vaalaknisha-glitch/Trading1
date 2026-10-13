"""Bybit S is POSITION side: Buy=liquidated long, Sell=liquidated short."""
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from statistics import mean,pstdev
from hashlib import sha256
from .models import Liquidation, LiquidationBucket, LiquidationCluster, LiquidationSnapshot


def normalize_liquidations(message):
    output=[]; occurrences=Counter()
    for r in message.get('data',[]):
        # No exchange liquidation ID exists. Preserve multiplicity within a batch.
        key=(r['s'],r['T'],r['S'],r['p'],r['v']); occurrences[key]+=1
        identity=sha256(repr((message.get('ts'),key,occurrences[key])).encode()).hexdigest()
        price,size=float(r['p']),float(r['v'])
        output.append(Liquidation(symbol=r['s'],timestamp=r['T'],side={'Buy':'LONG','Sell':'SHORT'}[r['S']],
            exchange_side=r['S'],price=price,size=size,notional=price*size,event_id=identity))
    return output


class LiquidationEngine:
    def __init__(self, symbol, limit=2880):
        self.symbol=symbol; self.limit=limit; self.buckets={}; self.events=deque(maxlen=10000)
        self.seen=OrderedDict(); self.observed_since=None; self.coverage_start=None; self.dirty=set()

    def add(self, rows):
        accepted=[]
        for r in rows:
            if r.symbol!=self.symbol: raise ValueError('Mixed liquidation symbols')
            if r.event_id in self.seen: continue
            self.seen[r.event_id]=True
            if len(self.seen)>20000: self.seen.popitem(last=False)
            key=int(r.timestamp.timestamp())//60*60
            b=self.buckets.setdefault(key,LiquidationBucket(timestamp=datetime.fromtimestamp(key,timezone.utc)))
            prefix='long' if r.side=='LONG' else 'short'
            setattr(b,prefix+'_notional',getattr(b,prefix+'_notional')+r.notional)
            setattr(b,prefix+'_count',getattr(b,prefix+'_count')+1)
            self.dirty.add(key); self.events.append(r); accepted.append(r)
            self.observed_since=min(self.observed_since,r.timestamp) if self.observed_since else r.timestamp
        if self.buckets:
            cutoff=max(self.buckets)-self.limit*60
            for k in list(self.buckets):
                if k<cutoff: self.buckets.pop(k);self.dirty.discard(k)
        return accepted

    def snapshot(self,now):
        end=int(now.timestamp()); windows={}
        for name,minutes in [('1m',1),('5m',5),('15m',15),('1h',60)]:
            out=LiquidationBucket(timestamp=now)
            for k,b in self.buckets.items():
                if end//60*60-minutes*60<k<=end:
                    for f in ('long_notional','short_notional','long_count','short_count'): setattr(out,f,getattr(out,f)+getattr(b,f))
            windows[name]=out
        current=windows['1m']; total=current.long_notional+current.short_notional
        key=end//60*60
        complete=self.coverage_start is not None and self.coverage_start.timestamp()<=key-60*60
        z=None
        if complete:
            history=[self.buckets[k].long_notional+self.buckets[k].short_notional if k in self.buckets else 0 for k in range(key-60*60,key,60)]
            avg,std=mean(history),pstdev(history)
            z=(total-avg)/std if std else None
        intensity='EXTREME' if z is not None and z>=5 else 'ELEVATED' if z is not None and z>=3 else 'NORMAL' if complete else 'UNDEFINED'
        side='BOTH' if current.long_notional and current.short_notional else 'LONG' if current.long_notional else 'SHORT' if current.short_notional else None
        state='EXTREME' if intensity=='EXTREME' else 'MIXED' if side=='BOTH' else 'LONG_FLUSH' if side=='LONG' else 'SHORT_SQUEEZE' if side=='SHORT' else 'NONE' if self.coverage_start else 'UNDEFINED'
        clusters=[]
        for r in sorted((r for r in self.events if 0<=(now-r.timestamp).total_seconds()<=3600),key=lambda r:r.timestamp):
            c=next((c for c in reversed(clusters) if c.side==r.side and (r.timestamp-c.end).total_seconds()<=60 and max(c.upper,r.price)/min(c.lower,r.price)-1<=.0025),None)
            if c:
                c.lower=min(c.lower,r.price);c.upper=max(c.upper,r.price);c.end=r.timestamp;c.size+=r.size;c.notional+=r.notional;c.count+=1
            else: clusters.append(LiquidationCluster(lower=r.price,upper=r.price,start=r.timestamp,end=r.timestamp,side=r.side,size=r.size,notional=r.notional,count=1))
        # Spatial grouping alone is not a statistical cluster. Require repeated events
        # and an elevated minute relative to an observed 60-minute baseline.
        for c in clusters:
            cluster_minute=int(c.end.timestamp())//60*60
            baseline_ready=self.coverage_start is not None and self.coverage_start.timestamp()<=cluster_minute-3600
            baseline=[(self.buckets[k].long_notional+self.buckets[k].short_notional) if k in self.buckets else 0 for k in range(cluster_minute-3600,cluster_minute,60)] if baseline_ready else []
            deviation=pstdev(baseline) if baseline else 0
            cluster_z=(c.notional-mean(baseline))/deviation if deviation else None
            if baseline_ready and c.count>=3 and cluster_z is not None and cluster_z>=3:
                c.classification='LIQUIDATION_CLUSTER_LONGS' if c.side=='LONG' else 'LIQUIDATION_CLUSTER_SHORTS'
                c.notional_zscore=cluster_z
        qualified=[c for c in clusters if c.classification]
        quality='LIVE' if self.coverage_start and self.coverage_start.timestamp()<=key-60 else 'INITIALIZING'
        if self.coverage_start is None and self.buckets: quality='GAPPED'
        # Missing observation must not be represented by a set of zero totals.
        if self.coverage_start is None: windows={};state='UNDEFINED'
        else:
            windows={name:value for name,value in windows.items() if self.coverage_start.timestamp()<=key-({'1m':1,'5m':5,'15m':15,'1h':60}[name]-1)*60}
        if '1m' not in windows:state='UNDEFINED';side=None
        return LiquidationSnapshot(data_quality=quality,imbalance=(current.long_notional-current.short_notional)/total if total and '1m' in windows else None,
            observed_since=self.observed_since,windows=windows,zscore=z,intensity=intensity,state=state,
            event='LIQUIDATION_SPIKE' if intensity in {'ELEVATED','EXTREME'} else None,side=side,clusters=qualified[-50:],
            series=[b for k,b in sorted(self.buckets.items()) if k<=end][-500:],complete=complete)
