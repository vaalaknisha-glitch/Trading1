"""Owner 4.11 PC «Каскадный лонг» on every coin: the bot's main feed carries only the list of 100 coins (turnover from
10 M USDT a day), but in the year check more than half of the cascade trades were on smaller coins with the same result
(ticks: turnover from 10 M 325 trades +5.6 % per trade, from 2 M 659 trades +5.9 %; poisk_2026-11-04/otchet.md).

Wide watches every other USDT perpetual with a 24 h turnover from cascade_wide_min_turnover_usdt: only 1-minute candles
(one light stream per coin, no book, no features), the last RING minutes per coin, and hands every closed minute to the
same cascade.Live as the list coins (so their dumps also count for a cascade). A signal enters through
Engine.enter_cascade like any other; the coin then joins the main feed while its trade is open (quotes for stop/timer).
"""
from __future__ import annotations

import asyncio
import json
import time
import zlib

import numpy as np
import websockets

from .bars import C, COLS

RING = 400                      # minutes kept per coin (ATR(14) over 300 minutes + the hour before)
PER_CONNECTION = 180            # kline streams per websocket (Binance allows 1024; small keeps a drop cheap)
REFRESH_S = 6 * 3600            # the coin list is rebuilt every 6 h
MINUTE = 60


def rest_row(r):
    """A REST 1m kline -> (open time s, bars.COLS row with the candle columns)."""
    row = np.full(len(COLS), np.nan)
    for c, v in zip(('open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades', 'taker_buy_base',
                     'taker_buy_quote'), (r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[9], r[10])):
        row[C[c]] = float(v)
    return int(r[0]) // 1000, row


class Minutes:
    """Last RING minutes of one coin on a contiguous grid (NaN rows fill holes), like engine.Ring but small and plain:
    one preallocated buffer, shifted only when full (a copy of every array every minute for ~400 coins would cost)."""

    CAP = RING + 600

    def __init__(self):
        self._t = np.zeros(self.CAP, dtype=np.int64)
        self._x = np.full((self.CAP, len(COLS)), np.nan)
        self.n = 0

    @property
    def t(self):
        return self._t[max(0, self.n - RING):self.n]

    @property
    def x(self):
        return self._x[max(0, self.n - RING):self.n]

    def _push(self, t, row):
        if self.n == self.CAP:
            self._t[:RING] = self._t[self.n - RING:self.n]
            self._x[:RING] = self._x[self.n - RING:self.n]
            self._x[RING:] = np.nan
            self.n = RING
        self._t[self.n] = t
        self._x[self.n] = row
        self.n += 1

    def append(self, t, row):
        if self.n and t <= self._t[self.n - 1]:
            i = self.n - 1 - (int(self._t[self.n - 1]) - t) // MINUTE
            if i >= max(0, self.n - RING):
                self._x[i] = np.where(np.isnan(row), self._x[i], row)
            return
        if self.n:
            first = max(int(self._t[self.n - 1]) + MINUTE, t - RING * MINUTE)
            if first > int(self._t[self.n - 1]) + MINUTE:
                self.n = 0                       # a hole longer than the ring: start again
            for gap in range(first, t, MINUTE):
                self._push(gap, np.full(len(COLS), np.nan))
        self._push(t, row)


class Wide:
    def __init__(self, engine):
        self.eng = engine
        self.symbols: list[str] = []
        self.minutes: dict[str, Minutes] = {}
        self.changed = asyncio.Event()
        self.state = {}               # connection -> state text
        self.counts = dict(minutes=0, signals=0, refreshed=None, backfilled=0)
        self.error = None
        self.tasks = []

    # ------------------------------------------------------------------ coin list
    def pick(self, tickers, listed, universe):
        """USDT perpetuals trading now (listed), not in the bot's list, 24 h quote turnover from the minimum."""
        lo = self.eng.settings.cascade_wide_min_turnover_usdt
        out = []
        for r in tickers:
            s = r.get('symbol')
            try:
                q = float(r.get('quoteVolume') or 0)
            except (TypeError, ValueError):
                continue
            if s in listed and s not in universe and q >= lo:
                out.append(s)
        return sorted(out)

    async def refresh(self):
        feed = self.eng.feed
        listed = await feed.candidates()
        tickers = await feed.get('/fapi/v1/ticker/24hr', weight=40)
        new = self.pick(tickers, listed, set(self.eng.universe))
        for sym in new:
            if sym not in self.minutes:
                await self.backfill(sym)
        self.symbols = new
        self.minutes = {s: m for s, m in self.minutes.items() if s in new}
        self.counts['refreshed'] = time.time()
        self.changed.set()

    async def backfill(self, sym):
        """The last RING closed minutes from REST (weight 2), so a coin is ready at once and not after 5 hours."""
        feed = self.eng.feed
        rows = await feed.get('/fapi/v1/klines', weight=2, symbol=sym, interval='1m', limit=RING)
        m = Minutes()
        now = feed.now()
        for r in rows:
            if r[6] >= (now - 1) * 1000:
                continue                 # still open
            t, row = rest_row(r)
            m.append(t, row)
        self.minutes[sym] = m
        self.counts['backfilled'] += 1

    # ------------------------------------------------------------------ minutes
    def minute(self, sym, t, row):
        """A closed minute of a wide coin: same cascade check as the list coins (Engine.on_minute)."""
        eng = self.eng
        if sym in eng.universe or eng.cascade is None:
            return None                  # the coin is in the main feed now: checked there
        m = self.minutes.setdefault(sym, Minutes())
        m.append(t, row)
        self.counts['minutes'] += 1
        g = eng.cascade.minute(sym, t, m.t, m.x)
        now = eng.feed.now()
        if g and now - (t + MINUTE) < 120:
            self.counts['signals'] += 1
            g['wide'] = True
            asyncio.get_running_loop().create_task(eng.enter_cascade(g, now))
        return g

    def message(self, data):
        k = data.get('k') if isinstance(data, dict) else None
        if not k or not k.get('x'):
            return
        t, row = rest_row([k['t'], k['o'], k['h'], k['l'], k['c'], k['v'], k['T'], k['q'], k['n'], k['V'], k['Q']])
        self.minute(k['s'], t, row)

    def mine(self, part, parts):
        return [s for s in self.symbols if zlib.crc32(s.encode()) % parts == part]

    def parts(self):
        return max(1, -(-len(self.symbols) // PER_CONNECTION))

    async def stream(self, part, parts):
        name = f'wide{part}'
        while True:
            coins = self.mine(part, parts)
            if not coins:
                self.state[name] = 'IDLE'
                await asyncio.sleep(30)
                continue
            try:
                self.state[name] = 'CONNECTING'
                async with websockets.connect('wss://fstream.binance.com/market/stream', ping_interval=20,
                                              ping_timeout=20, max_queue=4096, max_size=2 ** 22) as ws:
                    want = [f'{s.lower()}@kline_1m' for s in coins]
                    for i in range(0, len(want), 100):
                        await ws.send(json.dumps(dict(method='SUBSCRIBE', params=want[i:i + 100], id=i + 1)))
                        await asyncio.sleep(0.3)      # Binance: at most 10 control messages per second
                    self.state[name] = f'LIVE ({len(coins)})'
                    seen = set(coins)
                    while True:
                        if set(self.mine(part, parts)) != seen:
                            break                     # the list changed: reconnect with the new coins
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        payload = json.loads(raw)
                        if 'data' in payload:
                            try:
                                self.message(payload['data'])
                            except Exception as exc:
                                self.error = f'minute: {type(exc).__name__}: {str(exc)[:120]}'
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.state[name] = 'RECONNECTING: ' + type(exc).__name__
                await asyncio.sleep(5)

    async def loop(self):
        while True:
            try:
                if self.eng.universe:
                    await self.refresh()
                    self.error = None
                else:
                    await asyncio.sleep(30)
                    continue
            except Exception as exc:
                self.error = f'список: {type(exc).__name__}: {str(exc)[:120]}'
                await asyncio.sleep(120)
                continue
            parts = self.parts()
            if len(self.tasks) != parts:
                for t in self.tasks:
                    t.cancel()
                self.tasks = [asyncio.create_task(self.stream(i, parts)) for i in range(parts)]
            await asyncio.sleep(REFRESH_S)

    def status(self):
        return dict(coins=len(self.symbols), ws=dict(self.state), minutes=self.counts['minutes'],
                    signals=self.counts['signals'], refreshed=self.counts['refreshed'], error=self.error,
                    min_turnover_usdt=self.eng.settings.cascade_wide_min_turnover_usdt)
