"""Tiered public evidence ingestion. Batches, leases, bounded queues and durable restart."""
import asyncio
import json
import time
from pathlib import Path
from datetime import datetime,timezone,timedelta
from .models import FlowConfig,Trade,FlowBucket,OrderFlowSnapshot,ObservationGap
from .trades import normalize_trades
from .delta import TradeAggregator
from .cvd import change,divergence
from .orderbook import OrderBook
from .volume_profile import trade_profile
from .storage import EvidenceStore
from backend.market.subscriptions import SubscriptionManager
from backend.derivatives.liquidations import LiquidationEngine,normalize_liquidations
from backend.derivatives.models import Liquidation,LiquidationBucket
from backend.derivatives.service import DerivativesService


class TierLimit(ValueError): pass


class EvidenceService:
    def __init__(self,rest,path,tickers,structure,config=None):
        if config is None:
            location=Path('config/phase4.json')
            config=FlowConfig.model_validate_json(location.read_text(encoding='utf-8')) if location.exists() else FlowConfig()
        self.config=config;self.tickers=tickers;self.structure=structure
        self.store=EvidenceStore(path,config);self.derivatives=DerivativesService(rest,self.store,config)
        self.flows={};self.books={};self.liquidations={};self.leases={};self.book_leases={}
        self.queue=asyncio.Queue(maxsize=config.queue_messages)
        self.manager=SubscriptionManager(self.enqueue,on_disconnect=self.disconnected)
        self.lock=asyncio.Lock();self.flush_lock=asyncio.Lock();self.pending=[];self.error=None;self.cache={};self.derivative_cache={}
        self.last_flush=0.;self.last_prune=0.;self.overflow=0
        self.profile_cache={}
        self.storage_paused=False

    async def ensure(self,symbol,book=False):
        async with self.lock:
            now=time.monotonic()
            expired=[s for s,until in self.leases.items() if until<now]
            if expired:
                await self.flush()
                for s in expired:
                    self.leases.pop(s,None);self.book_leases.pop(s,None)
                    self.flows.pop(s,None);self.books.pop(s,None);self.liquidations.pop(s,None)
                    for k in list(self.cache):
                        if k[0]==s:self.cache.pop(k,None)
                    for k in list(self.derivative_cache):
                        if k[0]==s:self.derivative_cache.pop(k,None)
            if symbol not in self.leases and len(self.leases)>=self.config.tier2_limit: raise TierLimit('Tier 2 active symbol limit reached')
            self.book_leases={s:t for s,t in self.book_leases.items() if t>=now}
            if book and symbol not in self.book_leases and len(self.book_leases)>=self.config.tier3_limit: raise TierLimit('Tier 3 order book limit reached')
            if symbol not in self.flows:
                flow=TradeAggregator(symbol,self.config);liq=LiquidationEngine(symbol,self.config.memory_minutes)
                def restore():
                    buckets=self.store.read('delta',symbol,self.config.memory_minutes)
                    raw=self.store.read('trade',symbol,self.config.memory_trades)
                    meta=self.store.read('meta',symbol,1)
                    lb=self.store.read('liq_bucket',symbol,self.config.memory_minutes)
                    lr=self.store.read('liquidation',symbol,10000)
                    return buckets,raw,meta,lb,lr
                buckets,raw,meta,lb,lr=await asyncio.to_thread(restore)
                flow.buckets={int(FlowBucket.model_validate(b).timestamp.timestamp()):FlowBucket.model_validate(b) for b in buckets}
                flow.latest_key=max(flow.buckets,default=0)
                for r in raw:
                    t=Trade.model_validate(r);flow.trades.append(t);flow.seen[t.trade_id]=t.timestamp.timestamp()
                if raw:
                    flow.floor=min(flow.seen.values())
                    flow.last_trade=max(t.timestamp for t in flow.trades)
                if meta:
                    m=meta[0];flow.observed_since=datetime.fromisoformat(m['observed_since']) if m.get('observed_since') else None
                    flow.gaps=m.get('gaps',0)+1
                    flow.floor=max(flow.floor,m.get('floor',float('-inf')))
                    flow.gap_records=[ObservationGap.model_validate(g) for g in m.get('observation_gaps',[])][-199:]
                    gap_start=datetime.fromisoformat(m['last_seen']) if m.get('last_seen') else datetime.now(timezone.utc)
                    if not flow.gap_records or flow.gap_records[-1].end is not None:
                        flow.gap_records.append(ObservationGap(start=gap_start,reason='Application restart or subscription resumed'))
                    if not raw and m.get('last_trade'):
                        flow.floor=max(flow.floor,datetime.fromisoformat(m['last_trade']).timestamp())
                liq.buckets={int(LiquidationBucket.model_validate(b).timestamp.timestamp()):LiquidationBucket.model_validate(b) for b in lb}
                for r in lr:
                    item=Liquidation.model_validate(r);liq.events.append(item);liq.seen[item.event_id]=True
                self.flows[symbol]=flow;self.liquidations[symbol]=liq;self.books[symbol]=OrderBook(symbol,self.config)
            self.leases[symbol]=now+self.config.lease_seconds
            if book:self.book_leases[symbol]=now+self.config.lease_seconds
            self.topics()

    def topics(self):
        topics={t for s in self.leases for t in (f'publicTrade.{s}',f'allLiquidation.{s}')}
        topics.update(f'orderbook.{self.config.book_depth}.{s}' for s in self.book_leases)
        self.manager.set_topics(set() if self.storage_paused else topics)

    def disconnected(self):
        for s,flow in self.flows.items():
            if not flow.gap_records or flow.gap_records[-1].end is not None:
                flow.gaps+=1
                flow.gap_records.append(ObservationGap(start=datetime.now(timezone.utc),reason='WebSocket disconnect or lost continuity'))
                flow.gap_records=flow.gap_records[-200:]
            flow.coverage_start=None
            self.liquidations[s].coverage_start=None;self.books[s].reset()
        while not self.queue.empty():
            try:self.queue.get_nowait()
            except asyncio.QueueEmpty:break

    async def enqueue(self,message):
        if self.storage_paused:return
        try:self.queue.put_nowait(message)
        except asyncio.QueueFull:
            self.overflow+=1
            raise RuntimeError('Evidence queue overflow: reconnect and invalidate coverage/book')

    def process(self,message):
        if self.storage_paused:return
        if len(self.pending)>=self.config.memory_trades:
            self.storage_paused=True;self.error='Persistence backpressure: observation paused'
            self.disconnected();self.topics();return
        topic=message['topic'];symbol=topic.split('.')[-1]
        if symbol not in self.flows:return
        now=datetime.now(timezone.utc);flow=self.flows[symbol];liq=self.liquidations[symbol]
        if topic.startswith('publicTrade.'):
            if flow.coverage_start is None:
                flow.coverage_start=now
                if flow.gap_records and flow.gap_records[-1].end is None:flow.gap_records[-1].end=now
            rows=flow.add(normalize_trades(message))
            self.pending.extend(self.store.record('trade',symbol,t.trade_id,t.timestamp.timestamp(),t.model_dump(mode='json')) for t in rows)
        elif topic.startswith('allLiquidation.'):
            rows=liq.add(normalize_liquidations(message))
            self.pending.extend(self.store.record('liquidation',symbol,t.event_id,t.timestamp.timestamp(),t.model_dump(mode='json')) for t in rows)
        elif topic.startswith('orderbook.'):
            if not self.books[symbol].apply(message):
                raise RuntimeError('Order book inconsistent: fresh connection snapshot required')

    async def flush(self):
        async with self.flush_lock:
            await self._flush()

    async def _flush(self):
        records=self.pending;self.pending=[]
        for s,flow in self.flows.items():
            for key in flow.dirty:
                if key in flow.buckets:records.append(self.store.record('delta',s,key,key,flow.buckets[key].model_dump(mode='json')))
            flow.dirty.clear()
            records.append(self.store.record('meta',s,'state',time.time(),dict(observed_since=flow.observed_since.isoformat() if flow.observed_since else None,
                gaps=flow.gaps,floor=flow.floor if flow.floor!=float('-inf') else -1,last_seen=datetime.now(timezone.utc).isoformat(),
                last_trade=flow.last_trade.isoformat() if flow.last_trade else None,
                observation_gaps=[g.model_dump(mode='json') for g in flow.gap_records])))
            liq=self.liquidations[s]
            for key in liq.dirty:
                if key in liq.buckets:records.append(self.store.record('liq_bucket',s,key,key,liq.buckets[key].model_dump(mode='json')))
            liq.dirty.clear()
        if not records:return
        try:
            await asyncio.to_thread(self.store.write,records);self.error=None
            if self.storage_paused:
                self.storage_paused=False;self.topics()
        except Exception as exc:
            self.pending=list({r[:3]:r for r in records+self.pending}.values());self.error=str(exc)
            # Backpressure on durable storage failures, never unbounded accumulation.
            if len(self.pending)>self.config.memory_trades:
                self.storage_paused=True;self.disconnected();self.topics()

    async def run(self):
        while True:
            try:
                message=await asyncio.wait_for(self.queue.get(),.2)
                self.process(message)
            except TimeoutError:pass
            except Exception as exc:
                self.error=str(exc);self.disconnected()
                # Manager restart request is consumed by its sender task.
                self.manager.request_reconnect(str(exc))
            for s in self.leases:
                if self.manager.connected and not self.storage_paused and f'publicTrade.{s}' in self.manager.active and self.flows[s].coverage_start is None:
                    f=self.flows[s];f.coverage_start=datetime.now(timezone.utc)
                    if f.gap_records and f.gap_records[-1].end is None:f.gap_records[-1].end=f.coverage_start
                if self.manager.connected and not self.storage_paused and f'allLiquidation.{s}' in self.manager.active and self.liquidations[s].coverage_start is None:
                    self.liquidations[s].coverage_start=datetime.now(timezone.utc)
            if time.monotonic()-self.last_flush>=self.config.flush_seconds:
                await self.flush();self.last_flush=time.monotonic()
            if time.monotonic()-self.last_prune>=300:
                try:await asyncio.to_thread(self.store.prune,time.time())
                except Exception as exc:self.error=str(exc)
                self.last_prune=time.monotonic()
            # Expire subscriptions even when there are no further HTTP requests.
            now=time.monotonic()
            expired_books=[s for s,t in self.book_leases.items() if t<now]
            if expired_books:
                for s in expired_books:
                    self.book_leases.pop(s,None)
                    if s in self.books:self.books[s].reset('Book lease expired')
                self.topics()
            expired=[s for s,t in self.leases.items() if t<now]
            if expired:
                await self.flush()
                for s in expired:
                    self.leases.pop(s,None);self.book_leases.pop(s,None)
                    self.flows.pop(s,None);self.books.pop(s,None);self.liquidations.pop(s,None)
                self.cache={k:v for k,v in self.cache.items() if k[0] in self.leases}
                self.derivative_cache={k:v for k,v in self.derivative_cache.items() if k[0] in self.leases}
                self.topics()

    async def snapshot(self,symbol,interval,book=False,window=None):
        await self.ensure(symbol,book)
        key=(symbol,interval);cached=self.cache.get(key) if window is None else None
        if cached and time.monotonic()-cached[0]<2:return cached[1]
        now=datetime.now(timezone.utc);flow=self.flows[symbol]
        rows=flow.series(interval,now,500);last=rows[-1] if rows else None
        live_bucket=flow.window(window or int(interval)*60,now) if flow.coverage_start else None
        quality='UNAVAILABLE' if self.error else 'GAPPED' if not self.manager.connected and flow.gaps else 'INITIALIZING' if flow.last_trade is None else 'STALE' if (now-flow.last_trade).total_seconds()>30 else 'LIVE'
        continuity='GAPPED' if flow.gaps else 'COMPLETE' if flow.coverage_start and (now-flow.coverage_start).total_seconds()>=60 else 'INITIALIZING'
        entry=self.structure.entries.get((symbol,interval))
        div=divergence(list(entry.engine.swings),flow.buckets,now,flow.coverage_start,interval) if entry else None
        d1=change(flow.buckets,now,1,flow.coverage_start)
        result=OrderFlowSnapshot(symbol=symbol,interval=interval,timestamp=now,status=quality,data_quality=quality,data_continuity=continuity,
            observation_gaps=flow.gap_records,session_complete=flow.coverage_start is not None and flow.coverage_start<=now.replace(hour=0,minute=0,second=0,microsecond=0),
            observed_since=flow.observed_since,last_trade=flow.last_trade,gaps=flow.gaps,rejected_late_trades=flow.rejected,duplicate_trades=flow.duplicates,
            bucket=live_bucket,current_cvd=last.cvd if last and last.timestamp.date()==now.date() else None,
            rolling_cvd=last.rolling_cvd if last else None,cvd_change_1m=d1,cvd_change_5m=change(flow.buckets,now,5,flow.coverage_start),
            cvd_change_15m=change(flow.buckets,now,15,flow.coverage_start),latest_cvd_divergence=div,
            aggression_state='BUYERS_DOMINANT' if live_bucket and (live_bucket.delta_percent or 0)>20 else 'SELLERS_DOMINANT' if live_bucket and (live_bucket.delta_percent or 0)<-20 else 'BALANCED' if live_bucket and live_bucket.trade_count else 'UNDEFINED',
            cvd_state='DIVERGING' if div else 'RISING' if d1 is not None and d1>0 else 'FALLING' if d1 is not None and d1<0 else 'FLAT' if d1==0 else 'UNDEFINED',
            book=self.books[symbol].snapshot(now),error=self.error)
        profile_value=await self.profile(symbol,interval,'rolling',self.config.profile_bins,200,None,None)
        result.trade_volume_profile_summary=profile_value.model_copy(update={'bins':[]})
        if window is None:self.cache[key]=(time.monotonic(),result)
        return result

    async def derivative_snapshot(self,symbol,interval):
        await self.ensure(symbol)
        key=(symbol,interval);cached=self.derivative_cache.get(key)
        if cached and time.monotonic()-cached[0]<self.config.rest_refresh_seconds:
            return cached[1].model_copy(update={'liquidations':self.liquidations[symbol].snapshot(datetime.now(timezone.utc))})
        result=await self.derivatives.snapshot(symbol,interval,self.tickers.get(symbol,{}),self.liquidations[symbol].snapshot(datetime.now(timezone.utc)))
        self.derivative_cache[key]=(time.monotonic(),result);return result

    async def profile(self,symbol,interval,profile,bins,bars,start,end):
        await self.ensure(symbol)
        cache_key=(symbol,interval,profile,bins,bars,start,end)
        cached=self.profile_cache.get(cache_key)
        if cached and time.monotonic()-cached[0]<5:return cached[1]
        now=datetime.now(timezone.utc)
        if profile=='rolling':start=now-timedelta(minutes=int(interval)*bars)
        elif profile=='session':start=now.replace(hour=0,minute=0,second=0,microsecond=0)
        flow=self.flows[symbol];trades=list(flow.trades)
        covered=bool(trades) and flow.coverage_start is not None and start is not None and flow.coverage_start<=start and min(t.timestamp for t in trades)<=start and (end is None or end<=now)
        result=await asyncio.to_thread(trade_profile,trades,bins=bins,value_area=self.config.value_area,profile=profile,start=start,end=min(end,now) if end else now,complete=covered)
        self.profile_cache[cache_key]=(time.monotonic(),result)
        while len(self.profile_cache)>32:self.profile_cache.pop(next(iter(self.profile_cache)))
        return result

    def status(self):
        return dict(tier2=list(self.leases),tier3=list(self.book_leases),tier2_limit=self.config.tier2_limit,tier3_limit=self.config.tier3_limit,
                    queue_messages=self.queue.qsize(),overflows=self.overflow,storage_error=self.error,storage_paused=self.storage_paused,websocket=self.manager.status())

    def context(self,symbol,interval):
        now=time.monotonic();fields={}
        flow=self.cache.get((symbol,interval));d=self.derivative_cache.get((symbol,'5' if interval=='1' else interval))
        if flow and now-flow[0]<10 and self.manager.connected:
            f=flow[1]
            fields.update(aggression_state=f.aggression_state,cvd_state=f.cvd_state,orderbook_state=f.book.state,
                          evidence_quality={'orderflow':f.data_quality,'continuity':f.data_continuity})
        if d and now-d[0]<self.config.rest_refresh_seconds*2:
            value=d[1]
            fields.update(participation_state=value.participation_state,oi_state=value.oi.state,price_oi_state=value.price_oi_state,funding_state=value.funding.state,
                positioning_state=value.positioning_state,liquidation_state=self.liquidations[symbol].snapshot(datetime.now(timezone.utc)).state if symbol in self.liquidations else 'UNDEFINED')
            fields.setdefault('evidence_quality',{}).update({'derivatives_'+k:v.value for k,v in value.data_quality.items()})
        return fields
