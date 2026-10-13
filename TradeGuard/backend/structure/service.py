"""Application adapter: seed once, append confirmations, repair gaps without repaint."""
import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from backend.market.models import Candle
from .engine import StructureEngine
from .models import StructureConfig


@dataclass
class Entry:
    engine: StructureEngine
    refreshed: float
    live_at: float = 0
    dirty: bool = False


class StructureService:
    def __init__(self,rest,config:StructureConfig|None=None,*,capacity=16,refresh_seconds=30):
        self.rest=rest;self.config=config or StructureConfig()
        self.capacity=capacity;self.refresh_seconds=refresh_seconds
        self.entries=OrderedDict();self._lock=asyncio.Lock();self._pending={}

    @staticmethod
    def _normalize(c):
        seconds=86400 if c.interval=='D' else int(c.interval)*60
        return c.model_copy(update={'confirmed':c.timestamp.timestamp()+seconds<=time.time()})

    def _seed(self,rows,daily):
        engine=StructureEngine(self.config,daily_history=daily)
        for c in rows:engine.update(c)
        return engine

    @staticmethod
    def _merge(engine,rows):
        for c in sorted(rows,key=lambda c:c.timestamp):
            if engine._confirmed is not None and c.timestamp<=engine._confirmed.timestamp:
                if c.timestamp==engine._confirmed.timestamp and c.confirmed:
                    old=engine._confirmed
                    if any(getattr(c,k)!=getattr(old,k) for k in ('open','high','low','close','volume')):
                        raise ValueError('Exchange corrected confirmed OHLCV; existing events retained. Restart/replay explicitly to use corrections.')
                continue
            if engine._latest and c.timestamp<engine._latest.timestamp:continue
            engine.update(c)

    async def get(self,symbol,interval):
        key=(symbol,interval)
        async with self._lock:
            entry=self.entries.get(key);now=time.monotonic()
            if entry is None or entry.dirty or now-max(entry.refreshed,entry.live_at)>=self.refresh_seconds:
                self._pending.setdefault(key,{})
                try:
                    if entry is None:
                        rows,daily=await asyncio.gather(self.rest.get_klines(symbol,interval,limit=1000),self.rest.get_klines(symbol,'D',limit=200))
                        rows=[self._normalize(c) for c in rows]
                        daily=[self._normalize(c) for c in daily]
                        if not rows:raise ValueError('No candles available')
                        engine=await asyncio.to_thread(self._seed,rows,[c for c in daily if c.confirmed])
                        entry=Entry(engine,time.monotonic())
                    else:
                        # Fetch backwards until the last committed bar is covered, then append forwards.
                        start=int(entry.engine._confirmed.timestamp.timestamp()*1000) if entry.engine._confirmed else 0
                        cursor=None;collected={}
                        for _ in range(100):
                            page=await self.rest.get_klines(symbol,interval,limit=1000,start=start,end=cursor)
                            if not page:break
                            for c in page:collected[c.timestamp]=self._normalize(c)
                            oldest=int(min(c.timestamp for c in page).timestamp()*1000)
                            if oldest<=start:break
                            if cursor is not None and oldest>cursor:raise ValueError('Backfill made no progress')
                            cursor=oldest-1
                        else:raise ValueError('Backfill exceeds 100 pages; explicit historical replay required')
                        if not collected:raise ValueError('No backfill candles available')
                        self._merge(entry.engine,list(collected.values()))
                    pending=self._pending[key]
                    self._merge(entry.engine,list(pending.values()))
                    entry.refreshed=time.monotonic();entry.dirty=False
                    self.entries[key]=entry
                finally:self._pending.pop(key,None)
            self.entries.move_to_end(key)
            while len(self.entries)>self.capacity:self.entries.popitem(last=False)
            return entry.engine

    def push(self,c:Candle):
        key=(c.symbol,c.interval)
        if key in self._pending:
            old=self._pending[key].get(c.timestamp)
            if old is None or not old.confirmed:self._pending[key][c.timestamp]=c
            return
        entry=self.entries.get(key)
        if entry is None:return
        if entry.dirty:return
        try:
            if entry.engine._confirmed and c.timestamp<entry.engine._confirmed.timestamp:return
            last=entry.engine._latest
            if last and c.timestamp.timestamp()>last.timestamp.timestamp()+int(c.interval)*60:
                raise ValueError('Gap requires REST backfill')
            entry.engine.update(c);entry.live_at=time.monotonic()
        except ValueError:
            entry.dirty=True

    def latest(self,symbol,interval):
        entry=self.entries.get((symbol,interval))
        if entry is None or entry.dirty:return None
        return {'snapshot':entry.engine.snapshot().model_dump(mode='json'),
                'market_state':entry.engine.market_state().model_dump(mode='json'),
                'revision':entry.engine.revision}
