"""Read-only position/execution transport. Never log auth/private payloads."""
import asyncio
import json
import logging
import time
from datetime import datetime, timezone

import websockets
from .auth import private_auth
from . import normalize


def now():
    return datetime.now(timezone.utc)


def stamp(p):
    return (int(p.updated_at.timestamp()*1000) if p.updated_at else None, p.seq)


def older(new, old):
    # Settings changes can keep the same seq; timestamps take precedence.
    if new[0] is not None and old[0] is not None and new[0] != old[0]:
        return new[0] < old[0]
    return new[1] is not None and old[1] is not None and new[1] >= 0 and old[1] >= 0 and new[1] < old[1]


class PrivatePositionStream:
    TOPIC = 'position.linear'
    EXECUTION_TOPIC = 'execution.linear'
    ORDER_TOPIC = 'order.linear'

    def __init__(self, account, connect=None):
        self.account=account
        self.connect=connect or websockets.connect
        self.status='DISABLED'
        self.last_message=None
        self.last_reconciliation=None
        self.reconnect_count=0
        self.watermarks={}
        self.rest_floor=None
        self.ws=None
        # websockets DEBUG includes auth frames: a dedicated non-propagating logger.
        self.logger=logging.Logger('tradeguard.private.silent', level=logging.CRITICAL+1)
        self.logger.addHandler(logging.NullHandler())
        self.logger.propagate=False

    @property
    def url(self):
        return {'mainnet':'wss://stream.bybit.com/v5/private',
                'testnet':'wss://stream-testnet.bybit.com/v5/private'}[self.account.config.environment]

    def public_status(self):
        return dict(private_position_stream_status=self.status,
                    last_private_position_message=self.last_message,
                    last_reconciliation=self.last_reconciliation,reconnect_count=self.reconnect_count)

    def reconcile(self, snapshot, previous, started):
        old={(p.symbol,p.position_idx):p for p in previous.positions}
        merged={}
        for p in snapshot.positions:
            key=(p.symbol,p.position_idx)
            prior=old.get(key)
            if not prior and key in self.watermarks and older(stamp(p),self.watermarks[key]):
                continue
            if prior and older(stamp(p),stamp(prior)):
                p=prior
            merged[key]=p
            self.watermarks[key]=stamp(p)
        for key,p in old.items():
            if key not in merged:
                if p.updated_at and p.updated_at > started:
                    merged[key]=p  # A newer known update beats an older REST request.
                else:
                    self.watermarks[key]=(int(started.timestamp()*1000),p.seq)
        self.rest_floor=int(started.timestamp()*1000)
        self.last_reconciliation=snapshot.synced_at
        return snapshot.model_copy(update={'positions':list(merged.values())})

    async def apply(self, message):
        if message.get('topic') == self.ORDER_TOPIC:
            async with self.account.refresh_lock:
                if self.account.status.read_only_verified:
                    received=now()
                    self.account.orders.last_message=received
                    self.account.orders.ingest(message['data'],received)
            return
        if message.get('topic') == self.EXECUTION_TOPIC:
            async with self.account.refresh_lock:
                if self.account.status.read_only_verified:
                    received=now()
                    self.account.executions.last_message=received
                    self.account.executions.ingest(message['data'],received)
            return
        if message.get('topic') != self.TOPIC:
            return
        async with self.account.refresh_lock:
            if not self.account.status.read_only_verified:
                return
            received=now()
            current={(p.symbol,p.position_idx):p for p in self.account.positions.positions}
            watermarks=dict(self.watermarks)
            changed=False
            closed=set()
            for raw in message['data']:
                if raw.get('category','linear') != 'linear' or not raw['symbol'].endswith('USDT'):
                    continue
                key=(raw['symbol'],int(raw['positionIdx']))
                size=normalize.number(raw.get('size'))
                if size is None or size < 0:raise ValueError('Invalid position update')
                incoming=(int(raw['updatedTime']) if raw.get('updatedTime') else None,
                          int(raw['seq']) if raw.get('seq') not in (None,'') else None)
                prior=current.get(key)
                reference=watermarks.get(key, (self.rest_floor,None))
                if older(incoming,reference):continue
                if prior is None and key in watermarks and incoming == reference and size > 0:continue
                # Missing ordering metadata cannot safely replace known REST state.
                if incoming[0] is None and incoming[1] is None:
                    raise ValueError('Position ordering unavailable')
                if size == 0:
                    if raw.get('side') not in ('','Buy','Sell',None):raise ValueError('Invalid side')
                    current.pop(key,None)
                    closed.add(key)
                else:
                    row={**raw,'avgPrice':raw.get('entryPrice',raw.get('avgPrice'))}
                    p=normalize.positions([row],self.account.status.environment,received).positions[0]
                    if prior and p.model_dump(exclude={'synced_at'}) == prior.model_dump(exclude={'synced_at'}):
                        continue
                    current[key]=p
                watermarks[key]=incoming
                changed=True
            self.last_message=received
            if changed:
                self.watermarks=watermarks
                self.account.positions=self.account.positions.model_copy(update={
                    'status':'LIVE','synced_at':received,'positions':list(current.values()),'error_code':None,'error_message':None})
                # An explicit close/reopen in one batch is a new observation lifecycle.
                self.account.observer.rows={key:(p,o) for key,(p,o) in self.account.observer.rows.items()
                                            if (p.symbol,p.position_idx) not in closed}
                self.account.observer.sync(self.account.positions)

    async def ack(self, ws, op):
        message=json.loads(await asyncio.wait_for(ws.recv(),10))
        if message.get('op') != op or message.get('success') is not True:
            raise ValueError('Private handshake failed')

    async def session(self):
        await self.account.refresh(force=True)
        if not self.account.status.read_only_verified:
            self.status='DISABLED' if not self.account.config.configured else 'ERROR'
            return
        if self.account.positions.status != 'LIVE':raise ValueError('REST unavailable')
        await self.account.executions.reconcile(self.account,force=True)
        await self.account.orders.reconcile(self.account,force=True)
        self.status='CONNECTING'
        async with self.connect(self.url,open_timeout=10,close_timeout=3,ping_interval=None,
                                max_queue=1024,logger=self.logger) as ws:
            self.ws=ws
            self.status='AUTHENTICATING'
            await ws.send(json.dumps(private_auth(self.account.config,int((time.time()+10)*1000))))
            await self.ack(ws,'auth')
            await ws.send(json.dumps({'op':'subscribe','args':[self.TOPIC,self.EXECUTION_TOPIC,self.ORDER_TOPIC]}))
            await self.ack(ws,'subscribe')
            # Socket buffers updates while REST reconciles the connection boundary.
            await self.account.refresh(force=True)
            await self.account.executions.reconcile(self.account,force=True)
            await self.account.orders.reconcile(self.account,force=True)
            if not self.account.status.read_only_verified or self.account.positions.status != 'LIVE':
                raise ValueError('Reconciliation unavailable')
            self.status='LIVE'
            last_pong=time.monotonic()
            next_ping=last_pong+20
            while True:
                delay=max(.01,next_ping-time.monotonic())
                try:
                    message=json.loads(await asyncio.wait_for(ws.recv(),delay))
                    if message.get('op')=='pong' or message.get('op')=='ping' and message.get('success') is True:
                        last_pong=time.monotonic()
                    elif message.get('topic') in {self.TOPIC,self.EXECUTION_TOPIC,self.ORDER_TOPIC}:
                        await self.apply(message)
                except asyncio.TimeoutError:
                    pass
                if time.monotonic()-last_pong>45:
                    self.status='STALE'
                    raise TimeoutError('Private heartbeat unavailable')
                if time.monotonic()>=next_ping:
                    await ws.send(json.dumps({'op':'ping'}))
                    next_ping=time.monotonic()+20

    async def maintain(self, market):
        while True:
            try:
                await self.account.refresh()
                await self.account.executions.reconcile(self.account)
                await self.account.orders.reconcile(self.account)
                if not self.account.status.read_only_verified and self.ws:
                    await self.ws.close()
                # Existing public ticker cache supplies mark observations, not a new feed.
                if self.account.positions.status=='LIVE':
                    async with self.account.refresh_lock:
                        received=now()
                        rows=[]
                        for p in self.account.positions.positions:
                            ticker=getattr(market,'raw_tickers',{}).get(p.symbol,{})
                            mark=normalize.number(ticker.get('markPrice'))
                            if mark and 0 <= received.timestamp()-ticker.get('_received_at',0)<5:
                                p=p.model_copy(update={'mark_price':mark,'synced_at':received})
                            rows.append(p)
                        self.account.positions=self.account.positions.model_copy(update={'positions':rows})
                        self.account.observer.sync(self.account.positions)
            except Exception:
                # Never log raw exception text from private transport or payloads.
                self.status='ERROR'
            await asyncio.sleep(1)

    async def run(self, market=None):
        if not self.account.config.configured:
            self.status='DISABLED'
            return
        maintenance=asyncio.create_task(self.maintain(market))
        backoff=1
        try:
            while True:
                try:
                    await self.session()
                except Exception:
                    self.status='RECONNECTING' if self.status=='LIVE' else 'ERROR'
                finally:
                    self.ws=None
                    for _,o in self.account.observer.rows.values():o.observation_gap=True
                    self.account.observer.version+=1
                await asyncio.sleep(backoff)
                self.reconnect_count+=1
                backoff=min(30,backoff*2)
        finally:
            maintenance.cancel()
            await asyncio.gather(maintenance,return_exceptions=True)
            self.status='DISABLED'
