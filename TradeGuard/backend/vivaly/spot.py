"""Owner 5.11 «Шпильки + фильтр»: live trades of the Binance SPOT pair of every futures coin the bot watches.

Research 5.11 (thread «Проверить фильтр фьючерс/спот для Шпилек», /mnt/project-files/trading/fyuchers_spot_shpilki_2026-11-05/
otchet.md): Binance ticks 11.2024-10.2026, 923 USDT-M coins with the delisted ones, honest fees.
- «Шпильки» on coins that also trade on Binance spot: +1.69 % per trade (1x), coins without spot +0.37 %.
- With spot: when the futures fill at -8 % came while spot had fallen at least 2 % less (the crash is a futures
  liquidation flush, not a real sale), +2.57 % per trade; spot fell nearly as much: +0.60 %. All 4 half-years better.
So wick.py places the order only on coins with a spot pair and withdraws it once spot falls as deep as
wick_depth_pct - wick_spot_gap_pct (6 %) below its own close of the reference minute.

Spot reference = the last spot trade before the end of the futures reference minute (the minute close of spot), the
spot drop = 1 - last spot trade / that reference. One websocket, <pair>@aggTrade streams (trade time from the exchange)."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import websockets

REST = 'https://api.binance.com'
WS = 'wss://stream.binance.com:9443/stream'
KEEP_MIN = 6                       # minute closes kept per pair
PAIRS_TTL_S = 6 * 3600             # the spot pair list is refreshed every 6 h


def spot_name(fut, pairs):
    """Futures coin -> its Binance spot USDT pair (1000PEPEUSDT -> PEPEUSDT, LUNA2USDT -> LUNAUSDT), None without one."""
    if fut in pairs:
        return fut
    for p in ('1000000', '1000', '1M'):
        if fut.startswith(p) and fut[len(p):] in pairs:
            return fut[len(p):]
    if fut == 'LUNA2USDT' and 'LUNAUSDT' in pairs:
        return 'LUNAUSDT'
    return None


class Spot:
    def __init__(self, on_trade=None):
        self.on_trade = on_trade            # callback(futures coin, now) on every spot trade of a watched pair
        self.pairs: set[str] = set()        # spot USDT pairs trading now
        self.pairs_t = 0.0
        self.map: dict[str, str] = {}       # futures coin -> spot pair (watched coins with a pair only)
        self.back: dict[str, list[str]] = {}
        self.last: dict[str, tuple[float, float]] = {}       # pair -> (trade time s, price)
        self.closes: dict[str, dict[int, float]] = {}        # pair -> minute open time -> close
        self.state = 'INIT'
        self.live_since = 0.0
        self.task = None
        self.changed = asyncio.Event()
        self.errors = 0
        self.last_error = ''

    # ------------------------------------------------------------------ pairs
    async def load_pairs(self):
        async with httpx.AsyncClient(base_url=REST, timeout=20, trust_env=False) as c:
            r = await c.get('/api/v3/exchangeInfo', params=dict(permissions='SPOT', symbolStatus='TRADING'))
            r.raise_for_status()
            info = r.json()
        pairs = {x['symbol'] for x in info.get('symbols', []) if x.get('quoteAsset') == 'USDT' and x.get('status') == 'TRADING'}
        if pairs:
            self.pairs, self.pairs_t = pairs, time.time()

    async def watch(self, coins):
        """The futures coins the bot watches now: their spot pairs get a stream (started on the first call)."""
        if not self.pairs or time.time() - self.pairs_t > PAIRS_TTL_S:
            try:
                await self.load_pairs()
            except Exception as exc:          # the old list stays; without any list no coin has spot (no order)
                self.errors += 1
                self.last_error = f'pairs: {type(exc).__name__}: {str(exc)[:120]}'
        m = {c: p for c in coins if (p := spot_name(c, self.pairs))}
        if m != self.map:
            self.map = m
            back: dict[str, list[str]] = {}
            for c, p in m.items():
                back.setdefault(p, []).append(c)
            self.back = back
            self.changed.set()
        if self.task is None:
            self.task = asyncio.create_task(self.stream())

    # ------------------------------------------------------------------ prices
    def has(self, coin):
        return coin in self.map

    def live(self):
        return self.state == 'LIVE'

    def trade(self, pair, t, price, now=None):
        """One spot trade (time s, price): the minute close of the pair moves on."""
        old = self.last.get(pair)
        if old is not None:
            m_old, m_new = int(old[0] // 60 * 60), int(t // 60 * 60)
            if m_new > m_old:
                cl = self.closes.setdefault(pair, {})
                cl[m_old] = old[1]
                for k in sorted(cl)[:-KEEP_MIN]:
                    del cl[k]
            elif t < old[0]:
                return                      # an older trade (reconnect replay): ignored
        self.last[pair] = (float(t), float(price))
        if self.on_trade:
            for c in self.back.get(pair, ()):
                self.on_trade(c, now if now is not None else time.time())

    def ref(self, coin, t):
        """Spot close of the minute that opened at t (the futures reference minute), None when unknown."""
        pair = self.map.get(coin)
        if pair is None:
            return None
        last = self.last.get(pair)
        if last is not None and last[0] < t + 60:
            return last[1]                  # no spot trade since that minute ended: the last trade is its close
        cl = self.closes.get(pair, {})
        older = [k for k in cl if t - 300 <= k <= t]
        return cl[max(older)] if older else None

    def drop(self, coin, t):
        """How far spot fell (%) below its close of the reference minute t, now; None when unknown."""
        ref = self.ref(coin, t)
        last = self.last.get(self.map.get(coin))
        if ref is None or last is None or not ref > 0:
            return None
        return (1 - last[1] / ref) * 100

    def status(self):
        return dict(state=self.state, pairs=len(self.map), errors=self.errors, last_error=self.last_error)

    # ------------------------------------------------------------------ stream
    def message(self, data):
        if data.get('e') != 'aggTrade':
            return
        self.trade(data['s'], int(data['T']) / 1000, float(data['p']))

    async def stream(self):
        failures = 0
        while True:
            if not self.map:
                self.state = 'IDLE'
                await self.changed.wait()
                self.changed.clear()
                continue
            try:
                self.state = 'CONNECTING'
                async with websockets.connect(WS, ping_interval=20, ping_timeout=20, max_queue=4096,
                                              max_size=2 ** 22) as ws:
                    subscribed, ident = set(), 0

                    async def sync():
                        nonlocal subscribed, ident
                        want = {f'{p.lower()}@aggTrade' for p in self.back}
                        for method, items in (('UNSUBSCRIBE', subscribed - want), ('SUBSCRIBE', want - subscribed)):
                            items = sorted(items)
                            for i in range(0, len(items), 100):
                                ident += 1
                                await ws.send(json.dumps(dict(method=method, params=items[i:i + 100], id=ident)))
                                await asyncio.sleep(0.3)      # Binance: at most 5 control messages per second
                        subscribed = want

                    self.changed.clear()
                    await sync()
                    self.state, self.live_since, failures = 'LIVE', time.time(), 0
                    while True:
                        if self.changed.is_set():
                            self.changed.clear()
                            await sync()
                        payload = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                        if 'data' in payload:
                            try:
                                self.message(payload['data'])
                            except Exception:
                                self.errors += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors += 1
                self.last_error = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.state = 'RECONNECTING: ' + type(exc).__name__
            await asyncio.sleep(1 if failures <= 1 else 5)
