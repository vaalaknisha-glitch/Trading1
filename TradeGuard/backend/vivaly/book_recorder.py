"""Per-second order book and taker-flow recorder of the bot's coin list (owner 1.11.2026: «запишем хотя бы неделю»).

A separate process (`python -m backend.vivaly.book_recorder run`), independent of trading: it only listens to the public
Binance USDT-M streams `<coin>@depth10@500ms` (best 10 levels each side, twice a second) and `<coin>@aggTrade` (every
market trade), and once a second writes one row per coin into `data/vivaly/book/<COIN>/<UTC day>.f32`:
mid price, the 10 bid and 10 ask levels as distance from mid in basis points and size in USDT, taker buy/sell USDT and
trade count of that second, the last trade price and the age of the book. The reader is `read(path)` below
(numpy structured array, `DTYPE`). Yesterday's files are gzipped at day change (`.f32.gz`, same reader).

The coin list is the bot's `universe.json` (re-read every 10 minutes). The watchdog (scripts/restart_helper.py) keeps the
process alive through `recorder.lock`; `status.json` next to the data shows what is going on. Nothing here is used by
the trading bot; the owner's research reads the files later. Recording stops by itself under DISK_MIN_GB free.
"""
import asyncio
import gzip
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
import numpy as np
from .config import HOME

OUT = HOME / 'book'
LEVELS = 10
DTYPE = np.dtype([('t', '<f8'), ('mid', '<f8'), ('bid_bps', '<f4', LEVELS), ('bid_usdt', '<f4', LEVELS),
                  ('ask_bps', '<f4', LEVELS), ('ask_usdt', '<f4', LEVELS), ('buy_usdt', '<f4'), ('sell_usdt', '<f4'),
                  ('trades', '<f4'), ('last', '<f8'), ('book_age_ms', '<f4')])
FIELDS = list(DTYPE.names)
STREAMS_PER_CONNECTION = 100     # Binance allows 200 per connection; half keeps the subscribe bursts short
BOOK_STALE_S = 5.0               # a book older than this is not written (connection gap)
UNIVERSE_EVERY_S = 600
FLUSH_EVERY_S = 10
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
WS_URLS = ['wss://fstream.binance.com/stream', 'wss://fstream.binance.com/market/stream']


def universe():
    """The bot's current coin list (universe.json written by the engine); [] when there is none yet."""
    try:
        return list(json.loads((HOME / 'universe.json').read_text(encoding='utf8')).get('symbols') or [])
    except (OSError, ValueError):
        return []


def day_of(t):
    return time.strftime('%Y-%m-%d', time.gmtime(t))


def path_of(symbol, day):
    return OUT / symbol / f'{day}.f32'


def read(path):
    """Rows of one coin-day file (plain or gzipped) as a numpy structured array of DTYPE."""
    path = Path(path)
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return np.frombuffer(raw[:len(raw) - len(raw) % DTYPE.itemsize], dtype=DTYPE)


def compress_day(day, log=None):
    """Gzips every coin file of `day` (yesterday's at day change); a file is replaced only after its .gz is complete."""
    n = 0
    for f in sorted(OUT.glob(f'*/{day}.f32')):
        gz = f.with_suffix('.f32.gz')
        try:
            with f.open('rb') as src, gzip.open(gz.with_suffix('.tmp'), 'wb', compresslevel=6) as dst:
                shutil.copyfileobj(src, dst)
            gz.with_suffix('.tmp').replace(gz)
            f.unlink()
            n += 1
        except OSError as exc:
            if log:
                log(f'compress {f.name}: {exc}')
    return n


class Lock:
    """One recorder at a time: byte 0 of recorder.lock is locked while running (the watchdog probes it the same way)."""
    def __init__(self, path):
        self.path, self.file = path, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('a+b')
        if self.path.stat().st_size == 0:
            self.file.write(b'0')
            self.file.flush()
        self.file.seek(0)
        if sys.platform == 'win32':
            import msvcrt
            try:
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                self.file.close()
                raise RuntimeError('book recorder already running') from None
        return self

    def __exit__(self, *_):
        if sys.platform == 'win32':
            import msvcrt
            self.file.seek(0)
            try:
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        self.file.close()


class Sampler:
    """Keeps the latest book and the running second of trades per coin; `row(symbol, t)` makes one record."""
    def __init__(self):
        self.book = {}      # symbol -> (received_at, bids[(price, qty)], asks[(price, qty)])
        self.flow = {}      # symbol -> [buy_usdt, sell_usdt, trades, last_price]
        self.counts = dict(depth=0, trades=0, rows=0, dropped=0)

    def on_depth(self, symbol, data, now):
        bids = [(float(p), float(q)) for p, q in data.get('b', [])[:LEVELS]]
        asks = [(float(p), float(q)) for p, q in data.get('a', [])[:LEVELS]]
        if bids and asks:
            self.book[symbol] = (now, bids, asks)
            self.counts['depth'] += 1

    def on_trade(self, symbol, data):
        price, qty = float(data['p']), float(data['q'])
        f = self.flow.setdefault(symbol, [0.0, 0.0, 0, 0.0])
        # m=True: the buyer is the maker, i.e. a market SELL hit the bid
        if data.get('m'):
            f[1] += price * qty
        else:
            f[0] += price * qty
        f[2] += 1
        f[3] = price
        self.counts['trades'] += 1

    def row(self, symbol, t):
        """The record of second `t` for `symbol`, or None without a fresh book. Resets the coin's trade second."""
        flow = self.flow.pop(symbol, None) or [0.0, 0.0, 0, 0.0]
        b = self.book.get(symbol)
        if not b or t - b[0] > BOOK_STALE_S:
            self.counts['dropped'] += 1
            return None
        got, bids, asks = b
        mid = (bids[0][0] + asks[0][0]) / 2
        if mid <= 0:
            return None
        r = np.zeros(1, DTYPE)[0]
        r['t'], r['mid'] = t, mid
        for name_bps, name_usdt, side in (('bid_bps', 'bid_usdt', bids), ('ask_bps', 'ask_usdt', asks)):
            bps = np.full(LEVELS, np.nan, np.float32)
            usdt = np.full(LEVELS, np.nan, np.float32)
            for i, (p, q) in enumerate(side[:LEVELS]):
                bps[i] = (p / mid - 1) * 1e4
                usdt[i] = p * q
            r[name_bps], r[name_usdt] = bps, usdt
        r['buy_usdt'], r['sell_usdt'], r['trades'] = flow[0], flow[1], flow[2]
        r['last'] = flow[3] if flow[3] else mid
        r['book_age_ms'] = (t - got) * 1000
        self.counts['rows'] += 1
        return r


class Writer:
    """Buffers rows per coin and appends them to the day files every FLUSH_EVERY_S seconds."""
    def __init__(self, out=OUT):
        self.out, self.buffer, self.last_flush, self.written = out, {}, time.time(), 0

    def add(self, symbol, row):
        self.buffer.setdefault((symbol, day_of(row['t'])), []).append(row)

    def flush(self, force=False):
        if not force and time.time() - self.last_flush < FLUSH_EVERY_S:
            return 0
        n = 0
        for (symbol, day), rows in list(self.buffer.items()):
            path = self.out / symbol / f'{day}.f32'
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('ab') as f:
                f.write(np.array(rows, DTYPE).tobytes())
            n += len(rows)
            del self.buffer[(symbol, day)]
        self.last_flush = time.time()
        self.written += n
        return n


class Recorder:
    def __init__(self):
        self.sampler, self.writer = Sampler(), Writer()
        self.symbols, self.symbols_at = [], 0.0
        self.ws_state, self.errors, self.changed = {}, {}, {}
        self.started, self.paused = time.time(), None
        self.day = day_of(time.time())
        OUT.mkdir(parents=True, exist_ok=True)
        self.logf = OUT / 'recorder.log'

    def log(self, text):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + text
        try:
            with self.logf.open('a', encoding='utf8') as f:
                f.write(line + '\n')
        except OSError:
            pass

    # -- the coin list and its split into connections
    def refresh_symbols(self):
        now = time.time()
        if now - self.symbols_at < UNIVERSE_EVERY_S:
            return
        self.symbols_at = now
        new = universe()
        if new and new != self.symbols:
            self.log(f'coins: {len(new)} (was {len(self.symbols)})')
            self.symbols = new
            for ev in self.changed.values():
                ev.set()

    def streams(self, kind, part):
        chunk = self.symbols[part * STREAMS_PER_CONNECTION:(part + 1) * STREAMS_PER_CONNECTION]
        suffix = '@depth10@500ms' if kind == 'depth' else '@aggTrade'
        return [s.lower() + suffix for s in chunk]

    async def stream(self, kind, part):
        """One websocket connection: subscribes to its streams, re-subscribes when the list changes, reconnects on errors."""
        import websockets
        name = f'{kind}{part}'
        self.changed[name] = asyncio.Event()
        failures = 0
        while True:
            want = self.streams(kind, part)
            if not want:
                self.ws_state[name] = 'IDLE'
                await self.changed[name].wait()
                self.changed[name].clear()
                continue
            url = WS_URLS[(failures // 2) % len(WS_URLS)]
            try:
                self.ws_state[name] = 'CONNECTING'
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192, max_size=2 ** 20) as ws:
                    self.ws_state[name] = 'LIVE'
                    subscribed, ident = set(), 0

                    async def sync():
                        nonlocal subscribed, ident
                        want = set(self.streams(kind, part))
                        for method, items in (('UNSUBSCRIBE', subscribed - want), ('SUBSCRIBE', want - subscribed)):
                            items = sorted(items)
                            for i in range(0, len(items), 50):
                                ident += 1
                                await ws.send(json.dumps(dict(method=method, params=items[i:i + 50], id=ident)))
                                await asyncio.sleep(0.3)
                        subscribed = want

                    await sync()
                    self.changed[name].clear()
                    while True:
                        if self.changed[name].is_set():
                            self.changed[name].clear()
                            await sync()
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        payload = json.loads(raw)
                        data = payload.get('data')
                        if not data:
                            if 'error' in payload:
                                self.errors[name] = str(payload)[:200]
                            continue
                        failures = 0
                        self.handle(data)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors[name] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.ws_state[name] = 'DOWN'
                self.log(f'{name}: {self.errors[name]}')
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))

    def handle(self, data):
        kind, symbol = data.get('e'), data.get('s')
        if not symbol:
            return
        if kind == 'depthUpdate':
            self.sampler.on_depth(symbol, data, time.time())
        elif kind == 'aggTrade':
            self.sampler.on_trade(symbol, data)

    # -- once a second
    async def sample_loop(self):
        while True:
            now = time.time()
            await asyncio.sleep(1 - (now % 1))
            t = float(int(time.time()))
            self.refresh_symbols()
            if self.disk_low():
                self.sampler.flow.clear()
                continue
            for s in self.symbols:
                r = self.sampler.row(s, t)
                if r is not None:
                    self.writer.add(s, r)
            self.writer.flush()
            day = day_of(t)
            if day != self.day:
                old, self.day = self.day, day
                self.writer.flush(force=True)
                threading.Thread(target=lambda: self.log(f'compressed {old}: {compress_day(old, self.log)} files'),
                                 daemon=True).start()

    def disk_low(self):
        free = shutil.disk_usage(OUT).free / 1e9
        low = free < DISK_MIN_GB
        if low and not self.paused:
            self.paused = time.time()
            self.log(f'paused: {free:.0f} GB free on disk (< {DISK_MIN_GB})')
        elif not low and self.paused:
            self.paused = None
            self.log('resumed: disk ok')
        return low

    async def status_loop(self):
        last = dict(self.sampler.counts)
        while True:
            await asyncio.sleep(STATUS_EVERY_S)
            c = dict(self.sampler.counts)
            rate = {k: round((c[k] - last[k]) / STATUS_EVERY_S, 1) for k in c}
            last = c
            fresh = sum(1 for s in self.symbols if (b := self.sampler.book.get(s)) and time.time() - b[0] <= BOOK_STALE_S)
            status = dict(t=time.time(), started=self.started, coins=len(self.symbols), fresh_books=fresh,
                          per_second=rate, totals=c, written=self.writer.written, ws=dict(self.ws_state),
                          errors=dict(self.errors), paused=self.paused, day=self.day,
                          disk_free_gb=round(shutil.disk_usage(OUT).free / 1e9, 1))
            tmp = OUT / 'status.tmp'
            try:
                tmp.write_text(json.dumps(status), encoding='utf8')
                tmp.replace(OUT / 'status.json')
            except OSError:
                pass

    async def run(self):
        self.refresh_symbols()
        parts = max(1, -(-max(len(self.symbols), 1) // STREAMS_PER_CONNECTION) + 1)   # one spare for list growth
        tasks = [self.stream(kind, part) for kind in ('depth', 'trades') for part in range(parts)]
        self.log(f'start: {len(self.symbols)} coins, {len(tasks)} connections')
        await asyncio.gather(*tasks, self.sample_loop(), self.status_loop())


def main():
    with Lock(OUT / 'recorder.lock'):
        rec = Recorder()
        try:
            asyncio.run(rec.run())
        finally:
            rec.writer.flush(force=True)


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] not in ('run',):
        print(__doc__)
    else:
        main()
