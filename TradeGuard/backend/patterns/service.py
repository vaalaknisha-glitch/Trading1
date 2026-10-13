"""Bounded lazy adapters. Only selected symbols obtain heavy evidence subscriptions."""
import asyncio
import time
from collections import OrderedDict
from datetime import datetime,timezone
from typing import Literal
from .config import Phase5Config
from .engine import PatternEngine,observed_patterns
from .models import Frame,HardGateResult,ScoreResult
from .common import Context
from .quality import assess
from .multitimeframe import context
from backend.scoring.engine import decide
from backend.orderflow.service import TierLimit


class PatternService:
    def __init__(self,market,config=None):
        self.market=market;self.config=config or Phase5Config.load()
        self.engines=OrderedDict();self.cache=OrderedDict();self.lock=asyncio.Lock()

    def merge(self,key,rows,days,structure_config):
        engine=self.engines.get(key)
        if engine is None or engine.last and rows and rows[0].timestamp>engine.last.timestamp:
            engine=PatternEngine(self.config,structure_config)
            engine.structure.periods.days=dict(days)
        for c in rows:
            if c.confirmed and (engine.last is None or c.timestamp>engine.last.timestamp):engine.update(c)
        self.engines[key]=engine;self.engines.move_to_end(key)
        while len(self.engines)>self.config.capacity:self.engines.popitem(last=False)
        return engine

    async def _evaluate(self,symbol,setup_interval='15',entry_interval='5'):
        key=(symbol,setup_interval,entry_interval)
        async with self.lock:
            cached=self.cache.get(key)
            if cached and time.monotonic()-cached[0]<self.config.cache_seconds:return cached[1],cached[2]
            now=datetime.now(timezone.utc);histories={};engines={};errors=[]
            intervals=list(dict.fromkeys([self.config.macro_interval,self.config.primary_interval,entry_interval,self.config.execution_interval,setup_interval]))
            for interval in intervals:
                try:
                    source=await self.market.structure.get(symbol,interval)
                    rows=list(source.candles);days=dict(source.periods.days)
                    engine=await asyncio.to_thread(self.merge,(symbol,interval),rows,days,source.config)
                    if engine.history:histories[interval]=list(engine.history);engines[interval]=engine
                except Exception as exc:
                    if interval==setup_interval:raise ValueError(f'Setup candle context unavailable: {exc}') from exc
                    errors.append(f'{interval}m unavailable: {exc}')
            engine=engines[setup_interval];base=engine.history[-1]
            flow=derivatives=None
            try:flow=await self.market.evidence.snapshot(symbol,entry_interval,True)
            except TierLimit as exc:
                errors.append(str(exc))
                try:flow=await self.market.evidence.snapshot(symbol,entry_interval)
                except TierLimit:pass
            except Exception as exc:errors.append('Order flow unavailable: '+str(exc))
            try:derivatives=await self.market.evidence.derivative_snapshot(symbol,'5' if setup_interval=='1' else setup_interval)
            except Exception as exc:errors.append('Derivatives unavailable: '+str(exc))
            now=datetime.now(timezone.utc)
            mtf=context(histories,now,entry_interval,self.config)
            contiguous=engine.contiguous and (now-base.timestamp).total_seconds()<int(setup_interval)*120
            frame=base.model_copy(update={'timestamp':now,'live_book_as_of':now,'flow':flow,'derivatives':derivatives,'mtf':mtf,'history_contiguous':contiguous})
            patterns=observed_patterns(engine,frame)
            ticker=self.market.tickers.get(symbol,{})
            price=ticker.get('last_price')
            received=self.market.raw_tickers.get(symbol,{}).get('_received_at',0)
            if now.timestamp()-received>60:price=None;errors.append('Live price stale/unavailable; entry disabled')
            entry_base=histories.get(entry_interval,[])
            entry_frame=entry_base[-1].model_copy(update={'flow':flow}) if entry_base else None
            result=decide(frame,patterns,list(engine.history)[:-1],self.config,entry_interval=entry_interval,price=price,entry_frame=entry_frame)
            if not entry_frame or entry_interval in mtf.missing:
                price=None;errors.append('Entry timeframe unavailable/stale; entry disabled')
            if price is None:
                result=result.model_copy(update={'entry_score':None,'entry_state':'NO_ENTRY','opportunity_state':'NO_ENTRY',
                    'hard_gates':result.hard_gates+(HardGateResult(code='STALE_PRICE',effect='NO_ENTRY',reason='Fresh quote unavailable'),),
                    'data_quality':result.data_quality.model_copy(update={'state':'DEGRADED' if result.data_quality.state!='UNUSABLE' else 'UNUSABLE','disabled':{**result.data_quality.disabled,'live_price':'STALE_OR_UNAVAILABLE'}}),
                    'confidence':'LOW','classification_confidence':min(49,result.classification_confidence),
                    'score_details':{**result.score_details,'entry':ScoreResult(value=None,coverage=0,explanation='Fresh quote unavailable')}})
            if errors:result=result.model_copy(update={'evidence_against':result.evidence_against+tuple(errors)})
            self.cache[key]=(time.monotonic(),result,entry_frame);self.cache.move_to_end(key)
            while len(self.cache)>self.config.capacity:self.cache.popitem(last=False)
            return result,entry_frame

    async def get(self,symbol,setup_interval='15',entry_interval='5',*,source: Literal['API','UI','REAL_POSITION_ADVISORY','POSITION_ADVISORY','REPLAY','SHADOW_WATCHER']='API'):
        result,entry_frame=await self._evaluate(symbol,setup_interval,entry_interval)
        if source=='SHADOW_WATCHER':
            # Explicit watcher only, including a result warmed by a non-Shadow caller.
            recorder=getattr(self.market,'shadow',None)
            if recorder is not None:
                signal=await asyncio.to_thread(recorder.observe,result,source=source)
                simulator=getattr(self.market,'shadow_simulator',None)
                planner=getattr(self.market,'shadow_planner',None)
                if signal is not None:
                    if planner is not None:
                        plan=await asyncio.to_thread(planner.observe,signal,result,entry_frame,self.config)
                        if plan is not None and plan.geometry_quality=='VALID' and simulator is not None:
                            await asyncio.to_thread(simulator.accept,signal,plan=plan)
                    elif simulator is not None:
                        await asyncio.to_thread(simulator.accept,signal)
        return result
