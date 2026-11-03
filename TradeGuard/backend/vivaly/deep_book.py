"""Full order book recorder (owner 3.11.2026: «нужно, чтобы полноценный стакан записывался»), research only.

Why: the per-second recorder (book_recorder.py) keeps only the best 10 levels, ~0.08 % from the price on XRP, so the big
resting orders («плотности») that scalpers trade from, usually 0.3–2 % away, are not in it. This process keeps the WHOLE
book of a fixed list of coins and once a second writes where the biggest orders are.

How the book is kept (Binance USDT-M «local order book» recipe): the diff stream `<coin>@depth@500ms` is buffered, a REST
snapshot `/fapi/v1/depth?limit=1000` is taken, events with u < lastUpdateId are dropped, the first applied event must have
U <= lastUpdateId <= u, every next event's pu must equal the previous u — otherwise the coin is synced again (new snapshot).
Levels the snapshot did not reach appear only when they change, so each row also says how far the snapshot reached
(`cover_bid_bps`, `cover_ask_bps`): walls beyond it are not reliable.

Coins: BTC, ETH, XRP, SOL and the first coins of the bot's list (universe.json, highest score first) up to N_COINS. The
list is fixed at the first start in `coins.json` (a week of the same coins); delete the file to pick again.

Once a second one row per coin into `data/vivaly/deep_book/<COIN>/<UTC day>.f32` (DTYPE below):
mid; how far the snapshot reached on each side; the TOP biggest bid and ask levels within ±BAND_PCT of the mid (distance
in basis points and size in USDT, biggest first); the USDT resting in each STEP_PCT band out to BAND_PCT per side; market
buys/sells in USDT, trade count, last/high/low trade price of the second; book age and number of levels known.
~0.5 KB a row: ~1 GB a day raw for 25 coins, yesterday's files are gzipped at day change. Reader: `read(path)`.
Stops writing below DISK_MIN_GB free; ends itself after STALL_EXIT_S without a row (the watchdog starts it again).
Nothing in the trading bot reads these files.
"""
import asyncio
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path
import numpy as np
from .config import HOME
from .book_recorder import Lock, WS_URLS, FIRST_URL, day_of, universe

OUT = HOME / 'deep_book'
FIXED = ['BTCUSDT', 'ETHUSDT', 'XRPUSDT', 'SOLUSDT']
N_COINS = 25
TOP = 20                 # biggest levels kept per side
BAND_PCT = 3.0           # only levels within ±3 % of the mid count
STEP_PCT = 0.25          # band sums every 0.25 %
NB = int(round(BAND_PCT / STEP_PCT))
KEEP_PCT = 20.0          # levels further than this are forgotten (memory)
DTYPE = np.dtype([('t', '<f8'), ('mid', '<f8'), ('cover_bid_bps', '<f4'), ('cover_ask_bps', '<f4'),
                  ('bid_bps', '<f4', TOP), ('bid_usdt', '<f4', TOP), ('ask_bps', '<f4', TOP), ('ask_usdt', '<f4', TOP),
                  ('bid_band', '<f4', NB), ('ask_band', '<f4', NB),
                  ('buy_usdt', '<f4'), ('sell_usdt', '<f4'), ('trades', '<f4'),
                  ('last', '<f8'), ('high', '<f8'), ('low', '<f8'), ('book_age_ms', '<f4'), ('levels', '<f4')])
REST = 'https://fapi.binance.com/fapi/v1/depth?symbol={}&limit=1000'
SNAPSHOT_GAP_S = 1.5     # weight 20 each: at most ~800 weight a minute of the 2400 limit
STREAMS_PER_CONNECTION = 13
BOOK_STALE_S = 5.0
FLUSH_EVERY_S = 10
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
STALL_EXIT_S = 600


def read(path):
    """Rows of one coin-day file (plain or gzipped) as a numpy structured array of DTYPE."""
    import gzip
    path = Path(path)
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return np.frombuffer(raw[:len(raw) - len(raw) % DTYPE.itemsize], dtype=DTYPE)


def pick_coins(listed, n=N_COINS):
    """FIXED first, then the bot's list in its order, n in all."""
    out = [s for s in FIXED]
    out += [s for s in listed if s not in out]
    return out[:n]


def coins(path=None):
    """The fixed coin list: coins.json if it is there, else picked now from universe.json and saved."""
    path = path or OUT / 'coins.json'
    try:
        got = json.loads(path.read_text(encoding='utf8')).get('symbols')
        if got:
            return list(got)
    except (OSError, ValueError):
        pass
    listed = universe()
    if not listed:
        return []
    got = pick_coins(listed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(symbols=got, t=time.time())), encoding='utf8')
    return got


class Book:
    """One coin's local order book kept from a snapshot plus the diff stream."""
    def __init__(self):
        self.bids, self.asks = {}, {}
        self.synced, self.lid, self.last_u = False, None, None
        self.buffer, self.got = [], 0.0
        self.cover_bid = self.cover_ask = None
        self.syncs = 0

    def reset(self, ev=None):
        self.bids, self.asks = {}, {}
        self.synced, self.lid, self.last_u = False, None, None
        self.buffer = [ev] if ev is not None else []

    @staticmethod
    def _apply(side, levels):
        for p, q in levels:
            p, q = float(p), float(q)
            if q > 0:
                side[p] = q
            else:
                side.pop(p, None)

    def on_snapshot(self, snap, now):
        """Starts the book from a REST snapshot and replays the buffered events. False: a gap, sync again."""
        self.bids = {float(p): float(q) for p, q in snap['bids'] if float(q) > 0}
        self.asks = {float(p): float(q) for p, q in snap['asks'] if float(q) > 0}
        self.cover_bid = min(self.bids) if self.bids else None
        self.cover_ask = max(self.asks) if self.asks else None
        self.lid, self.last_u, self.synced, self.got = int(snap['lastUpdateId']), None, True, now
        self.syncs += 1
        buf, self.buffer = self.buffer, []
        for i, ev in enumerate(buf):
            if self.on_event(ev, now) == 'gap':
                self.buffer = buf[i:]             # the snapshot is older than these events: keep them for the next one
                return False
        return True

    def on_event(self, ev, now):
        """'wait' (buffered until a snapshot), 'old' (before the snapshot), 'ok', or 'gap' (book dropped, needs a snapshot)."""
        if not self.synced:
            self.buffer.append(ev)
            if len(self.buffer) > 600:            # ~5 min of events with no snapshot: keep the newest
                self.buffer = self.buffer[-300:]
            return 'wait'
        u, first = int(ev['u']), int(ev['U'])
        if self.last_u is None:
            if u < self.lid:
                return 'old'
            if first > self.lid:
                self.reset(ev)
                return 'gap'
        elif int(ev.get('pu', -1)) != self.last_u:
            self.reset(ev)
            return 'gap'
        self._apply(self.bids, ev.get('b', []))
        self._apply(self.asks, ev.get('a', []))
        self.last_u, self.got = u, now
        if self.bids and self.asks and max(self.bids) >= min(self.asks):   # crossed: something was missed
            self.reset()
            return 'gap'
        return 'ok'

    def prune(self, mid):
        lo, hi = mid * (1 - KEEP_PCT / 100), mid * (1 + KEEP_PCT / 100)
        self.bids = {p: q for p, q in self.bids.items() if p >= lo}
        self.asks = {p: q for p, q in self.asks.items() if p <= hi}


def side_stats(levels, mid, sign):
    """(bps[TOP], usdt[TOP]) of the biggest levels within the band, biggest first, and band sums[NB]."""
    bps = np.full(TOP, np.nan, np.float32)
    usdt = np.full(TOP, np.nan, np.float32)
    band = np.zeros(NB, np.float32)
    if not levels:
        return bps, usdt, band
    p = np.fromiter(levels.keys(), float, len(levels))
    q = np.fromiter(levels.values(), float, len(levels))
    dist = sign * (p / mid - 1) * 100            # % away from the mid, >= 0 on the right side
    m = (dist >= 0) & (dist < BAND_PCT)
    p, u, dist = p[m], p[m] * q[m], dist[m]
    if len(u):
        k = min(TOP, len(u))
        idx = np.argpartition(-u, k - 1)[:k]
        idx = idx[np.argsort(-u[idx])]
        bps[:k] = (p[idx] / mid - 1) * 1e4
        usdt[:k] = u[idx]
        band = np.bincount(np.minimum((dist / STEP_PCT).astype(int), NB - 1), weights=u, minlength=NB).astype(np.float32)
    return bps, usdt, band


class Sampler:
    def __init__(self):
        self.books = {}     # symbol -> Book
        self.flow = {}      # symbol -> [buy_usdt, sell_usdt, trades, last, high, low]
        self.counts = dict(depth=0, trades=0, rows=0, dropped=0, gaps=0)
        self.need = []      # symbols waiting for a snapshot

    def book(self, symbol):
        return self.books.setdefault(symbol, Book())

    def on_depth(self, symbol, data, now):
        self.counts['depth'] += 1
        b = self.book(symbol)
        r = b.on_event(data, now)
        if r == 'gap':
            self.counts['gaps'] += 1
        if not b.synced and symbol not in self.need:
            self.need.append(symbol)

    def on_trade(self, symbol, data):
        price, qty = float(data['p']), float(data['q'])
        f = self.flow.setdefault(symbol, [0.0, 0.0, 0, price, price, price])
        if data.get('m'):
            f[1] += price * qty
        else:
            f[0] += price * qty
        f[2] += 1
        f[3] = price
        f[4] = max(f[4], price)
        f[5] = min(f[5], price)
        self.counts['trades'] += 1

    def row(self, symbol, t):
        flow = self.flow.pop(symbol, None)
        b = self.books.get(symbol)
        if not b or not b.synced or not b.bids or not b.asks or t - b.got > BOOK_STALE_S:
            self.counts['dropped'] += 1
            return None
        mid = (max(b.bids) + min(b.asks)) / 2
        r = np.zeros(1, DTYPE)[0]
        r['t'], r['mid'] = t, mid
        r['cover_bid_bps'] = (b.cover_bid / mid - 1) * 1e4 if b.cover_bid else np.nan
        r['cover_ask_bps'] = (b.cover_ask / mid - 1) * 1e4 if b.cover_ask else np.nan
        r['bid_bps'], r['bid_usdt'], r['bid_band'] = side_stats(b.bids, mid, -1)
        r['ask_bps'], r['ask_usdt'], r['ask_band'] = side_stats(b.asks, mid, 1)
        if flow:
            r['buy_usdt'], r['sell_usdt'], r['trades'] = flow[0], flow[1], flow[2]
            r['last'], r['high'], r['low'] = flow[3], flow[4], flow[5]
        else:
            r['last'] = r['high'] = r['low'] = mid
        r['book_age_ms'] = (t - b.got) * 1000
        r['levels'] = len(b.bids) + len(b.asks)
        self.counts['rows'] += 1
        return r


def whole_rows(path, log=None):
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    extra = size % DTYPE.itemsize
    if extra:
        with path.open('r+b') as f:
            f.truncate(size - extra)
        if log:
            log(f'{path.parent.name}/{path.name}: cut {extra} bytes of a half-written row')
    return extra


def compress_day(day, out=None, log=None):
    """Gzips every coin file of `day`; a file is replaced only after its .gz is complete, an old .gz is never overwritten."""
    import gzip
    out = out or OUT
    n = 0
    for f in sorted(out.glob(f'*/{day}.f32')):
        gz, k = f.with_suffix('.f32.gz'), 2
        while gz.exists():
            gz, k = f.with_name(f'{f.stem}.{k}.f32.gz'), k + 1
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


class Writer:
    def __init__(self, out=OUT, log=None):
        self.out, self.buffer, self.last_flush, self.written = out, {}, time.time(), 0
        self.log, self.checked = log, set()

    def add(self, symbol, row):
        self.buffer.setdefault((symbol, day_of(row['t'])), []).append(row)

    def flush(self, force=False):
        if not force and time.time() - self.last_flush < FLUSH_EVERY_S:
            return 0
        n = 0
        for (symbol, day), rows in list(self.buffer.items()):
            path = self.out / symbol / f'{day}.f32'
            path.parent.mkdir(parents=True, exist_ok=True)
            if path not in self.checked:
                whole_rows(path, self.log)
                self.checked.add(path)
            with path.open('ab') as f:
                f.write(np.array(rows, DTYPE).tobytes())
            n += len(rows)
            del self.buffer[(symbol, day)]
        self.last_flush = time.time()
        self.written += n
        return n


def fetch_snapshot(symbol):
    req = urllib.request.Request(REST.format(symbol), headers={'User-Agent': 'vivaly-deep-book'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


class Recorder:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.logf = OUT / 'recorder.log'
        self.sampler, self.writer = Sampler(), Writer(log=self.log)
        self.symbols = []
        self.last_t, self.progress_at = 0.0, time.time()
        self.ws_state, self.errors = {}, {}
        self.started, self.paused = time.time(), None
        self.day = day_of(time.time())
        self.snapshots = 0

    def log(self, text):
        try:
            with self.logf.open('a', encoding='utf8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')
        except OSError:
            pass

    def streams(self, kind, part):
        chunk = self.symbols[part * STREAMS_PER_CONNECTION:(part + 1) * STREAMS_PER_CONNECTION]
        suffix = '@depth@500ms' if kind == 'depth' else '@aggTrade'
        return [s.lower() + suffix for s in chunk]

    async def stream(self, kind, part):
        import websockets
        name = f'{kind}{part}'
        failures = 0
        while True:
            want = self.streams(kind, part)
            if not want:
                self.ws_state[name] = 'IDLE'
                return
            url = WS_URLS[(FIRST_URL.get(kind, 0) + failures // 2) % len(WS_URLS)] + '?streams=' + '/'.join(want)
            try:
                self.ws_state[name] = 'CONNECTING'
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192,
                                              max_size=2 ** 22) as ws:
                    self.ws_state[name] = 'LIVE'
                    self.log(f'{name}: {url[:60]}… {len(want)} streams')
                    while True:
                        payload = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                        data = payload.get('data')
                        if not data:
                            if 'error' in payload:
                                self.errors[name + '.reply'] = str(payload)[:200]
                                self.log(f'{name}: reply {str(payload)[:200]}')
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
                if kind == 'depth':                  # events were lost: these books must be synced again
                    for s in self.symbols[part * STREAMS_PER_CONNECTION:(part + 1) * STREAMS_PER_CONNECTION]:
                        self.sampler.book(s).reset()
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))

    def handle(self, data):
        kind, symbol = data.get('e'), data.get('s')
        if not symbol:
            return
        if kind == 'depthUpdate':
            self.sampler.on_depth(symbol, data, time.time())
        elif kind == 'aggTrade':
            self.sampler.on_trade(symbol, data)

    async def snapshot_loop(self):
        """Takes REST snapshots for the coins that need one, one at a time (rate limit)."""
        while True:
            await asyncio.sleep(SNAPSHOT_GAP_S)
            need = self.sampler.need
            while need and self.sampler.book(need[0]).synced:
                need.pop(0)
            if not need:
                continue
            sym = need.pop(0)
            b = self.sampler.book(sym)
            if not b.buffer:                       # wait for the first buffered event, then snapshot
                need.append(sym)
                continue
            try:
                snap = await asyncio.to_thread(fetch_snapshot, sym)
            except Exception as exc:
                self.errors['rest'] = f'{sym} {type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'snapshot {sym}: {self.errors["rest"]}')
                need.append(sym)
                await asyncio.sleep(10)
                continue
            self.snapshots += 1
            if not b.on_snapshot(snap, time.time()):
                need.append(sym)

    async def sample_loop(self):
        n = 0
        while True:
            await asyncio.sleep(1 - (time.time() % 1))
            t = float(int(time.time()))
            if t <= self.last_t:
                continue
            self.last_t = t
            if self.disk_low():
                self.sampler.flow.clear()
                continue
            for s in self.symbols:
                r = self.sampler.row(s, t)
                if r is not None:
                    self.writer.add(s, r)
            if self.writer.flush():
                self.progress_at = time.time()
            n += 1
            if n % 60 == 0:
                for b in self.sampler.books.values():
                    if b.synced and b.bids and b.asks:
                        b.prune((max(b.bids) + min(b.asks)) / 2)
            day = day_of(t)
            if day != self.day:
                old, self.day = self.day, day
                self.writer.flush(force=True)
                threading.Thread(target=lambda: self.log(f'compressed {old}: {compress_day(old, log=self.log)} files'),
                                 daemon=True).start()

    def stall_guard(self):
        while True:
            time.sleep(30)
            if self.paused:
                self.progress_at = time.time()
                continue
            idle = time.time() - self.progress_at
            if idle > STALL_EXIT_S:
                self.log(f'stalled: nothing written for {idle:.0f} s (ws {self.ws_state}), exiting for a fresh start')
                os._exit(3)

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
            now = time.time()
            fresh = sum(1 for s in self.symbols if (b := self.sampler.books.get(s)) and b.synced and now - b.got <= BOOK_STALE_S)
            status = dict(t=now, started=self.started, pid=os.getpid(), coins=len(self.symbols), fresh_books=fresh,
                          last_write=self.progress_at, per_second=rate, totals=c, snapshots=self.snapshots,
                          waiting_sync=list(self.sampler.need), written=self.writer.written, ws=dict(self.ws_state),
                          errors=dict(self.errors), paused=self.paused, day=self.day,
                          disk_free_gb=round(shutil.disk_usage(OUT).free / 1e9, 1))
            tmp = OUT / 'status.tmp'
            try:
                tmp.write_text(json.dumps(status), encoding='utf8')
                tmp.replace(OUT / 'status.json')
            except OSError:
                pass

    async def run(self):
        while not self.symbols:
            self.symbols = coins()
            if not self.symbols:
                self.log('no coin list yet (universe.json), waiting')
                self.progress_at = time.time()
                await asyncio.sleep(60)
        parts = -(-len(self.symbols) // STREAMS_PER_CONNECTION)
        tasks = [self.stream(kind, part) for kind in ('depth', 'trades') for part in range(parts)]
        self.log(f'start: {len(self.symbols)} coins {",".join(self.symbols)}, {len(tasks)} connections')
        today = self.day
        threading.Thread(target=lambda: [self.log(f'compressed {d} (left from before the start): {compress_day(d, log=self.log)} files')
                                         for d in sorted({f.stem for f in OUT.glob('*/*.f32') if f.stem < today})],
                         daemon=True).start()
        threading.Thread(target=self.stall_guard, daemon=True).start()
        await asyncio.gather(*tasks, self.snapshot_loop(), self.sample_loop(), self.status_loop())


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
