"""Cached public REST histories; each source fails independently."""
import asyncio
import time
from datetime import datetime,timezone
from .models import Observation,DerivativesSnapshot
from .open_interest import open_interest
from .funding import funding
from .long_short import positioning
from .state import price_oi,participation
from math import isfinite
from backend.orderflow.models import DataQuality

PERIODS={'5':'5min','15':'15min','30':'30min','60':'1h','240':'4h','1440':'1d'}


class DerivativesService:
    def __init__(self,rest,store,config):
        self.rest,self.store,self.config=rest,store,config
        self.histories={};self.fresh={};self.errors={};self.locks={}

    async def history(self,symbol,kind,interval='5'):
        if interval not in PERIODS: raise ValueError('Unsupported derivatives period')
        key=(symbol,kind,interval if kind!='funding' else '')
        async with self.locks.setdefault(key,asyncio.Lock()):
            if time.monotonic()-self.fresh.get(key,float('-inf'))<self.config.rest_refresh_seconds:
                return self.histories.get(key,[])
            storage_kind=kind+':'+key[2]
            old=self.histories.get(key)
            if old is None: old=[Observation.model_validate(r) for r in await asyncio.to_thread(self.store.read,storage_kind,symbol,1000)]
            try:
                endpoint={'oi':'/v5/market/open-interest','funding':'/v5/market/funding/history','ratio':'/v5/market/account-ratio'}[kind]
                params={'category':'linear','symbol':symbol,'limit':200}
                if kind!='funding': params['intervalTime' if kind=='oi' else 'period']=PERIODS[interval]
                result=await self.rest.request(endpoint,params)
                rows=[]
                for r in result.get('list',[]):
                    stamp=r['fundingRateTimestamp'] if kind=='funding' else r['timestamp']
                    value=r[{'oi':'openInterest','funding':'fundingRate','ratio':'buyRatio'}[kind]]
                    row=Observation(timestamp=int(stamp),value=float(value),secondary=float(r['sellRatio']) if kind=='ratio' else None)
                    if row.timestamp.timestamp()>time.time(): continue
                    if kind=='oi' and row.value<0: raise ValueError('Negative open interest')
                    if kind=='ratio' and not (0<=row.value<=1 and 0<=row.secondary<=1): raise ValueError('Invalid account ratio')
                    rows.append(row)
                merged={r.timestamp:r for r in old+rows}
                old=sorted(merged.values(),key=lambda r:r.timestamp)[-1000:]
                records=[self.store.record(storage_kind,symbol,r.timestamp.isoformat(),r.timestamp.timestamp(),r.model_dump(mode='json')) for r in rows]
                await asyncio.to_thread(self.store.write,records)
                self.errors.pop(key,None)
            except Exception as exc:
                self.errors[key]=str(exc)
            self.histories[key]=old;self.fresh[key]=time.monotonic()
            # Bound HTTP-accessed period caches, including locks for inactive keys.
            if len(self.histories)>128:
                oldest=min(self.fresh,key=self.fresh.get)
                if oldest!=key:
                    self.histories.pop(oldest,None);self.fresh.pop(oldest,None);self.errors.pop(oldest,None)
            return old

    async def snapshot(self,symbol,interval,ticker,liquidations):
        oi,fees,ratios=await asyncio.gather(self.history(symbol,'oi',interval),self.history(symbol,'funding'),self.history(symbol,'ratio',interval))
        now=datetime.now(timezone.utc)
        def number(key):
            try:
                value=float(ticker[key]) if ticker.get(key) not in (None,'') else None
                return value if value is not None and isfinite(value) else None
            except (ValueError,TypeError): return None
        oi_stats=open_interest(oi,self.config.stats_window)
        current_fee=number('fundingRate')
        result=DerivativesSnapshot(symbol=symbol,interval=interval,timestamp=now,
            oi_timestamp=oi[-1].timestamp if oi else None,funding_timestamp=fees[-1].timestamp if fees else None,
            ratio_timestamp=ratios[-1].timestamp if ratios else None,current_oi=number('openInterest'),current_funding=current_fee,
            oi=oi_stats,funding=funding(fees,current_fee,self.config.stats_window),liquidations=liquidations,
            participation_state=participation(oi_stats),**positioning(ratios))
        next_time=number('nextFundingTime')
        if next_time: result.next_funding_time=datetime.fromtimestamp(next_time/1000,timezone.utc)
        if next_time: result.seconds_until_funding=max(0,next_time/1000-now.timestamp())
        if result.funding.change is not None:
            result.funding_trend='RISING' if result.funding.change>0 else 'FALLING' if result.funding.change<0 else 'FLAT'
        # Join price at the same two OI timestamps, never 24h ticker change against 5m OI.
        if len(oi)>=2:
            try:
                candles=await self.rest.get_klines(symbol,interval if interval!='1440' else 'D',limit=5)
                lookup={c.timestamp:c.open for c in candles}
                a,b=oi[-2:]
                if a.timestamp in lookup and b.timestamp in lookup:
                    result.price_oi_state=price_oi(lookup[b.timestamp]/lookup[a.timestamp]-1,oi_stats.change_percent)
            except Exception as exc: result.errors['price_alignment']=str(exc)
        result.errors.update({k[1]+':'+k[2]:v for k,v in self.errors.items() if k[0]==symbol})
        for kind,rows in [('oi',oi),('funding',fees),('ratio',ratios)]:
            stale=bool(rows) and (now-rows[-1].timestamp).total_seconds()>(86400 if kind=='funding' else int(interval)*120+120)
            result.data_quality[kind]=DataQuality('UNAVAILABLE' if not rows else 'STALE' if stale or any(k.startswith(kind+':') for k in result.errors) else 'LIVE')
        received=ticker.get('_received_at')
        result.data_quality['current_ticker']=DataQuality('UNAVAILABLE' if received is None else 'LIVE' if now.timestamp()-received<=60 else 'STALE')
        return result
