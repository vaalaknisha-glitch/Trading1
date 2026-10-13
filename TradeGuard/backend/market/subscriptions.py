"""One connection, dynamic topic sets, acknowledged subscriptions and reconnects."""
import asyncio
import json
import time
import websockets
from .logging import get_logger

log = get_logger(__name__)

class SubscriptionManager:
    def __init__(self, handler, *, connect=websockets.connect, retry_delay=2, on_disconnect=None):
        self.handler, self.connect, self.retry_delay = handler, connect, retry_delay
        self.desired = set()
        self.active = set()
        self.connected = False
        self.error = None
        self.last_update = None
        self.latency_ms = None
        self._changed = asyncio.Event()
        self._pending = {}
        self._sequence = 0
        self._pending_since = {}
        self.on_disconnect = on_disconnect
        self._reconnect_reason = None

    def request_reconnect(self, reason):
        self._reconnect_reason = reason
        self.connected = False
        self.active.clear()
        self._changed.set()

    def set_topics(self, topics):
        self.desired = set(topics)
        self._changed.set()

    def status(self):
        return dict(status='online' if self.connected else 'offline',
                    active_subscriptions=len(self.active), requested_subscriptions=len(self.desired),
                    last_market_update=self.last_update, latency_ms=self.latency_ms, error=self.error)

    async def sync(self, socket):
        for op, topics in [('unsubscribe', self.active - self.desired), ('subscribe', self.desired - self.active)]:
            pending = set().union(*(t for o, t in self._pending.values() if o == op))
            topics = sorted(topics - pending)
            for offset in range(0, len(topics), 50):
                batch = set(topics[offset:offset + 50])
                self._sequence += 1
                rid = str(self._sequence)
                self._pending[rid] = (op, batch)
                self._pending_since[rid] = time.monotonic()
                await socket.send(json.dumps(dict(op=op, args=sorted(batch), req_id=rid)))
                await asyncio.sleep(0.1)

    async def handle(self, message):
        rid = message.get('req_id')
        if rid in self._pending:
            op, topics = self._pending.pop(rid)
            self._pending_since.pop(rid, None)
            if message.get('success') is not True:
                raise RuntimeError(f"Subscription rejected: {message}")
            if op == 'subscribe': self.active.update(topics)
            else: self.active.difference_update(topics)
            self._changed.set()
        if message.get('topic') in self.desired:
            self.last_update = time.time() * 1000
            if message.get('ts'):
                self.latency_ms = max(0, self.last_update - float(message['ts']))
            await self.handler(message)

    async def run(self):
        while True:
            try:
                async with self.connect('wss://stream.bybit.com/v5/public/linear', ping_interval=20, ping_timeout=20) as socket:
                    self.connected, self.error = True, None
                    self._changed.set()
                    async def sender():
                        while True:
                            try: await asyncio.wait_for(self._changed.wait(), 20)
                            except TimeoutError: await socket.send(json.dumps({'op': 'ping'}))
                            if self._reconnect_reason:
                                reason, self._reconnect_reason = self._reconnect_reason, None
                                raise RuntimeError(reason)
                            if any(time.monotonic() - sent > 30 for sent in self._pending_since.values()):
                                raise TimeoutError("Subscription acknowledgment timeout")
                            self._changed.clear()
                            await self.sync(socket)
                    async def receiver():
                        async for raw in socket:
                            await self.handle(json.loads(raw))
                    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in done: task.result()
                    finally:
                        for task in tasks: task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.error = str(exc)
                log.warning('subscription_reconnect', error=str(exc))
            finally:
                self.connected = False
                self.active.clear()
                self._pending.clear()
                self._pending_since.clear()
                if self.on_disconnect: self.on_disconnect()
            await asyncio.sleep(self.retry_delay)
