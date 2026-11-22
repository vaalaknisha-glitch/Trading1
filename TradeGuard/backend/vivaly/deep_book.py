"""Full order book recorder (owner 3.11.2026: «нужно, чтобы полноценный стакан записывался»), research only.

Why: the per-second recorder (book_recorder.py) keeps only the best 10 levels, ~0.08 % from the price on XRP, so the big
resting orders («плотности») that scalpers trade from, usually 0.3–2 % away, are not in it. This process keeps the WHOLE
book of a fixed list of coins and once a second writes where the biggest orders are.

How the book is kept (Binance USDT-M «local order book» recipe): the diff stream `<coin>@depth@500ms` is buffered, a REST
snapshot `/fapi/v1/depth?limit=1000` is taken, events with u < lastUpdateId are dropped, the first applied event must have
U <= lastUpdateId <= u, every next event's pu must equal the previous u — otherwise the coin is synced again (new snapshot).
Levels the snapshot did not reach appear only when they change, so each row also says how far the snapshot reached
(`cover_bid_bps`, `cover_ask_bps`): walls beyond it are not reliable.

Coins (owner 4.11.2026, «пул 50 монет, ±15 %»; 10.11 21:12 PC «давай расширим до 100 монет самых активных»): FIXED (his 7
+ the 30 most traded Binance futures of October 2026) plus the bot's whole coin list (`universe.json`, the ~100 most traded
perps, re-read every UNIVERSE_EVERY_S: a coin that enters the list is recorded within 10 minutes, one that leaves stays
until the list changes again), at most FIXED_MAX in all, plus N_DYNAMIC slots picked every DYNAMIC_EVERY_S among all other USDT perps from the `!miniTicker@arr` stream (one message a
second with every coin's price and 24 h volume): «буря» (1-minute ATR(14) >= 1.234 % of the price), памп/каскад (price
moved >= MOVE_PCT in 30 min), volume spike (last 10 minutes >= VOL_X times the 24 h average pace). A coin with an event keeps
its slot DYNAMIC_HOLD_S after its last event (the reversal is recorded too); free slots go to the most active coins below
the thresholds. Held slots survive a restart (`dynamic.json`). Fixed coins Binance does not list are skipped (log).

Once a second one row per coin into `<recordings dir>/deep_book_15/<COIN>/<UTC day>.f32` (DTYPE below; the folder comes
from recordings.json, see book_recorder.py; without it `data/vivaly/deep_book_15/`):
mid; how far the snapshot reached on each side; the TOP biggest bid and ask levels within ±BAND_PCT of the mid and the
TOP_NEAR biggest within ±NEAR_PCT (distance in basis points and size in USDT, biggest first); the USDT resting in each band
of BAND_EDGES per side (0.25 % steps to 3 %, then 1 % steps to 15 %); market buys/sells in USDT, trade count, last/high/low
trade price of the second; book age and number of levels known. The REST snapshot holds 1000 levels: on BTC/ETH that is a
fraction of a percent, so far levels there show up only when they change (cover_*). ~0.7 KB a row: ~3 GB a day raw for 50
coins, yesterday's files are gzipped at day change. Reader: `read(path)`; the old ±3 % files of 3–4.11 (folder `deep_book`,
25 coins) are read with DTYPE_3.
Lock, status.json, recorder.log and dynamic.json stay in `data/vivaly/deep_book/` on C.
Stops writing below DISK_MIN_GB free or when the recordings folder is missing; ends itself after STALL_EXIT_S without a
row (the watchdog starts it again).
Nothing in the trading bot reads these files.
"""
import asyncio
import json
import os
import queue
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
from .config import HOME
from .book_recorder import Lock, WS_URLS, FIRST_URL, day_of, data_root, storage_problem, free_gb, universe

OUT = HOME / 'deep_book'         # lock, status.json, recorder.log, dynamic.json (always on C)
DATA_NAME = 'deep_book_15'       # 4.11: the ±15 % rows (another layout than the ±3 % files in deep_book/)
# owner 4.11: his 7, then the 30 most traded Binance USDT-M perps of October 2026
FIXED = ['BTCUSDT', 'ETHUSDT', 'XRPUSDT', 'ADAUSDT', 'LTCUSDT', 'TRXUSDT', 'XLMUSDT',
         'ZECUSDT', 'SOLUSDT', 'NEARUSDT', 'HYPEUSDT', 'BNBUSDT', 'DOGEUSDT', '1000PEPEUSDT', 'WLDUSDT', 'ENAUSDT',
         'SUIUSDT', 'PUMPUSDT', 'UNIUSDT', 'STRKUSDT', 'AVAXUSDT', 'FILUSDT', 'LINKUSDT', 'TAOUSDT', 'AAVEUSDT',
         'TIAUSDT', 'ONDOUSDT', 'ARBUSDT', 'INJUSDT', 'BCHUSDT', 'TRUMPUSDT', 'DOTUSDT', 'XMRUSDT', 'FETUSDT',
         'PENGUUSDT', 'APTUSDT', 'OPUSDT']
N_DYNAMIC = 13
FIXED_MAX = 156          # 10.11: FIXED + the bot's list (100), the connections for it are opened at the start (spare ones idle);
                         # 22.11: + the coins of the «Стакан v3» model (104, model_coins): 12 connections of 13 per kind
UNIVERSE_EVERY_S = 600   # how often the bot's list is read again
DYNAMIC_EVERY_S = 600
DYNAMIC_HOLD_S = 2 * 3600
STORM_ATR_PCT = 1.234    # «Шорт буря»: 1-minute ATR(14) >= 1.234 % of the price
MOVE_PCT = 5.0           # памп / каскад: price moved this much in 30 minutes
VOL_X = 4.0              # volume spike: last 10 minutes >= 4x the 24 h average pace
DYNAMIC_MIN_QUOTE = 5e6  # 24 h turnover below this (USDT) is not picked
TOP = 20                 # biggest levels kept per side within BAND_PCT
TOP_NEAR = 10            # and within NEAR_PCT
BAND_PCT = 15.0          # only levels within ±15 % of the mid count
NEAR_PCT = 3.0
BAND_EDGES = np.array([k * 0.25 for k in range(13)] + [float(k) for k in range(4, 16)])   # 0, 0.25 … 3, 4 … 15 %
NB = len(BAND_EDGES) - 1
KEEP_PCT = 20.0          # levels further than this are forgotten (memory)
DTYPE = np.dtype([('t', '<f8'), ('mid', '<f8'), ('cover_bid_bps', '<f4'), ('cover_ask_bps', '<f4'),
                  ('bid_bps', '<f4', TOP), ('bid_usdt', '<f4', TOP), ('ask_bps', '<f4', TOP), ('ask_usdt', '<f4', TOP),
                  ('near_bid_bps', '<f4', TOP_NEAR), ('near_bid_usdt', '<f4', TOP_NEAR),
                  ('near_ask_bps', '<f4', TOP_NEAR), ('near_ask_usdt', '<f4', TOP_NEAR),
                  ('bid_band', '<f4', NB), ('ask_band', '<f4', NB),
                  ('buy_usdt', '<f4'), ('sell_usdt', '<f4'), ('trades', '<f4'),
                  ('last', '<f8'), ('high', '<f8'), ('low', '<f8'), ('book_age_ms', '<f4'), ('levels', '<f4')])
# the 3–4.11 files (folder deep_book/, ±3 %, 0.25 % bands, no near_*): kept readable
DTYPE_3 = np.dtype([('t', '<f8'), ('mid', '<f8'), ('cover_bid_bps', '<f4'), ('cover_ask_bps', '<f4'),
                    ('bid_bps', '<f4', TOP), ('bid_usdt', '<f4', TOP), ('ask_bps', '<f4', TOP), ('ask_usdt', '<f4', TOP),
                    ('bid_band', '<f4', 12), ('ask_band', '<f4', 12),
                    ('buy_usdt', '<f4'), ('sell_usdt', '<f4'), ('trades', '<f4'),
                    ('last', '<f8'), ('high', '<f8'), ('low', '<f8'), ('book_age_ms', '<f4'), ('levels', '<f4')])
MAGIC = b'VB1\n'         # head of a UDP row to the bot (stakan.py: pack / unpack)
REST = 'https://fapi.binance.com/fapi/v1/depth?symbol={}&limit=1000'
SNAPSHOT_GAP_S = 1.5     # weight 20 each: at most ~800 weight a minute of the 2400 limit
STREAMS_PER_CONNECTION = 13
BOOK_STALE_S = 5.0
FLUSH_EVERY_S = 10
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
STALL_EXIT_S = 600


LATE_LOG_S = 2.0         # 22.11: the per-second loop woke this late (seconds skipped): written to the log


def model_coins(root=None):
    """Owner 22.11.2026 (thread «Проверить запись стакана в боте»): the coins of the «Стакан v3» model must all be recorded,
    its service (stakan3_live.py on the PC) reads this recorder's files and lists its coins (`syms`) in every signals file
    `<recordings dir>/stakan3/signals.json`. Until 22.11 the recorder took only FIXED + the bot's list: 20–22 of the 104
    model coins were recorded only while a dynamic slot held them (21.11: STX 0.6 %, POL 0.7 % of the day), the model saw
    82 coins. [] when there is no such file."""
    try:
        p = (root or data_root() or HOME) / 'stakan3' / 'signals.json'
        return [s for s in json.loads(p.read_text(encoding='utf8')).get('syms') or [] if isinstance(s, str)]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def read(path):
    """Rows of one coin-day file (plain or gzipped) as a numpy structured array: DTYPE, or DTYPE_3 for the old ±3 % files."""
    import gzip
    path = Path(path)
    dtype = DTYPE if DATA_NAME in path.parts else DTYPE_3
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return np.frombuffer(raw[:len(raw) - len(raw) % dtype.itemsize], dtype=dtype)


def data_dir(root=None):
    """Where the ±15 % day files are (research reads them here): `<recordings dir>/deep_book_15`, else data/vivaly/."""
    return (root or data_root() or HOME) / DATA_NAME


class Movers:
    """1-minute prices and 24 h turnover of every USDT perp from `!miniTicker@arr`, and the dynamic slots picked from them."""
    def __init__(self, fixed=FIXED, n=N_DYNAMIC, hold_s=DYNAMIC_HOLD_S):
        self.fixed, self.n, self.hold_s = set(fixed), n, hold_s
        self.bars = {}      # symbol -> {minute: [high, low, close]}
        self.quote = {}     # symbol -> [(t, 24 h quote volume)], the last ~15 min
        self.held = {}      # symbol -> time of its last event
        self.slots, self.why = [], {}
        self.allowed = None  # USDT-M perpetuals that are trading (exchangeInfo); None: every coin of the stream

    def on_ticker(self, data, now):
        for d in data if isinstance(data, list) else [data]:
            s = d.get('s', '')
            # 4.11 night: Binance lists a perp with Chinese letters (龙虾USDT); its REST snapshot failed every 10 s and
            # held up the other coins' snapshots. Only plain Latin names are recorded.
            if not s.endswith('USDT') or s in self.fixed or not s.isascii():
                continue
            c, q = float(d['c']), float(d.get('q') or 0)
            m = int(now // 60)
            bars = self.bars.setdefault(s, {})
            b = bars.get(m)
            if b is None:
                bars[m] = [c, c, c]
                for old in [k for k in bars if k < m - 40]:
                    del bars[old]
            else:
                b[0], b[1], b[2] = max(b[0], c), min(b[1], c), c
            qs = self.quote.setdefault(s, [])
            if not qs or now - qs[-1][0] >= 10:
                qs.append((now, q))
                while qs and now - qs[0][0] > 900:
                    qs.pop(0)

    def score(self, s, now):
        """(score, reason): score >= 1 is an event (storm / move / volume), below 1 only how active the coin is."""
        bars = self.bars.get(s) or {}
        m = int(now // 60)
        done = [bars[k] for k in range(m - 30, m) if k in bars]          # closed minutes of the last half hour
        if len(done) < 15:
            return 0.0, ''
        last14 = done[-14:]
        atr = 100 * float(np.mean([(h - l) / c for h, l, c in last14 if c > 0]))
        move = 100 * (done[-1][2] / done[0][2] - 1) if done[0][2] > 0 else 0.0
        vol = 0.0
        qs = self.quote.get(s) or []
        old = [q for t, q in qs if now - t >= 540]
        if old and qs[-1][1] >= DYNAMIC_MIN_QUOTE:
            pace = qs[-1][1] / 144                                        # an average 10 minutes of the last 24 h
            vol = (qs[-1][1] - old[-1] + pace) / pace if pace > 0 else 0.0  # Δ24 h = last 10 min − same 10 min a day ago
        if qs and qs[-1][1] < DYNAMIC_MIN_QUOTE:
            return 0.0, ''
        parts = [(atr / STORM_ATR_PCT, f'буря ATR {atr:.2f} %'), (abs(move) / MOVE_PCT, f'{"памп" if move > 0 else "каскад"} {move:+.1f} % за 30 мин'),
                 (vol / VOL_X, f'объём x{vol:.1f}')]
        return max(parts)

    def pick(self, now):
        """The slots for the next DYNAMIC_EVERY_S: coins with an event in the last hold_s (latest first), then the most active."""
        scored = {s: self.score(s, now) for s in list(self.bars) if self.allowed is None or s in self.allowed}
        for s, (sc, why) in scored.items():
            if sc >= 1:
                self.held[s] = now
                self.why[s] = why
        self.held = {s: t for s, t in self.held.items() if now - t <= self.hold_s and s not in self.fixed}
        slots = sorted(self.held, key=lambda s: -self.held[s])[:self.n]
        rest = sorted((s for s in scored if s not in slots and scored[s][0] > 0), key=lambda s: -scored[s][0])
        for s in rest[:self.n - len(slots)]:
            self.why[s] = scored[s][1] + ' (без события)'
            slots.append(s)
        self.slots = slots
        return slots

    def save(self, path):
        try:
            path.write_text(json.dumps(dict(held=self.held, why=self.why, slots=self.slots, t=time.time())), encoding='utf8')
        except OSError:
            pass

    def load(self, path, now):
        try:
            got = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            return
        self.held = {s: float(t) for s, t in (got.get('held') or {}).items()
                     if now - float(t) <= self.hold_s and s not in self.fixed and s.isascii()}
        self.why = {s: w for s, w in (got.get('why') or {}).items() if s in self.held}
        self.slots = sorted(self.held, key=lambda s: -self.held[s])[:self.n]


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


def biggest(p, u, mid, n):
    """(bps[n], usdt[n]) of the n biggest levels, biggest first, NaN where there are fewer."""
    bps = np.full(n, np.nan, np.float32)
    usdt = np.full(n, np.nan, np.float32)
    if len(u):
        k = min(n, len(u))
        idx = np.argpartition(-u, k - 1)[:k]
        idx = idx[np.argsort(-u[idx])]
        bps[:k] = (p[idx] / mid - 1) * 1e4
        usdt[:k] = u[idx]
    return bps, usdt


def side_stats(levels, mid, sign):
    """(bps[TOP], usdt[TOP]) of the biggest levels within ±BAND_PCT, (bps[TOP_NEAR], usdt[TOP_NEAR]) within ±NEAR_PCT,
    and the band sums[NB] (BAND_EDGES)."""
    band = np.zeros(NB, np.float32)
    if not levels:
        return biggest([], [], mid, TOP) + biggest([], [], mid, TOP_NEAR) + (band,)
    p = np.fromiter(levels.keys(), float, len(levels))
    q = np.fromiter(levels.values(), float, len(levels))
    dist = sign * (p / mid - 1) * 100            # % away from the mid, >= 0 on the right side
    m = (dist >= 0) & (dist < BAND_PCT)
    p, u, dist = p[m], p[m] * q[m], dist[m]
    near = dist < NEAR_PCT
    if len(u):
        idx = np.clip(np.searchsorted(BAND_EDGES, dist, side='right') - 1, 0, NB - 1)
        band = np.bincount(idx, weights=u, minlength=NB).astype(np.float32)
    return biggest(p, u, mid, TOP) + biggest(p[near], u[near], mid, TOP_NEAR) + (band,)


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
        r['bid_bps'], r['bid_usdt'], r['near_bid_bps'], r['near_bid_usdt'], r['bid_band'] = side_stats(b.bids, mid, -1)
        r['ask_bps'], r['ask_usdt'], r['near_ask_bps'], r['near_ask_usdt'], r['ask_band'] = side_stats(b.asks, mid, 1)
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
    out = out or data_dir()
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
    """Rows to the day files. 22.11: `flush()` (synchronous, the shutdown and the tests) or, while recording, `hand_over()`:
    the buffer goes to a writer thread, so a slow drive (E is a USB SSD; research reads it at full speed) never holds up
    the per-second loop and the websockets (on 20–22.11 the loop lost whole seconds and connections their keepalive)."""
    def __init__(self, out, log=None):
        self.out, self.buffer, self.last_flush, self.written = out, {}, time.time(), 0
        self.log, self.checked = log, set()
        self.queue, self.thread, self.error, self.done_at, self.slow, self.pending = queue.Queue(), None, None, None, 0, 0
        self.lock = threading.Lock()

    def add(self, symbol, row):
        self.buffer.setdefault((symbol, day_of(row['t'])), []).append(row)

    def hand_over(self, force=False):
        """The buffer to the writer thread (started on first use); True when something was handed over."""
        if not force and time.time() - self.last_flush < FLUSH_EVERY_S:
            return False
        self.last_flush = time.time()
        if not self.buffer:
            return False
        buf, self.buffer = self.buffer, {}
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._work, name='deep-book-writer', daemon=True)
            self.thread.start()
        if self.queue.qsize() > 60:                # ~10 min the drive could not keep up: the oldest part is dropped
            try:
                self.queue.get_nowait()
                with self.lock:
                    self.pending -= 1
            except queue.Empty:
                pass
            if self.log:
                self.log('writer: the drive does not keep up, 10 s of rows dropped')
        with self.lock:
            self.pending += 1
        self.queue.put(buf)
        return True

    def _work(self):
        while True:
            buf = self.queue.get()
            t0 = time.time()
            try:
                self.write(buf)
                self.error, self.done_at = None, time.time()
            except OSError as exc:                 # the drive went away in the middle of a write: these rows are lost
                self.error = f'{type(exc).__name__}: {str(exc)[:160]}'
                if self.log:
                    self.log(f'write: {self.error}')
            with self.lock:
                self.pending -= 1
            if time.time() - t0 > 5:
                self.slow += 1
                if self.log:
                    self.log(f'writer: a 10 s part took {time.time() - t0:.1f} s (slow drive)')

    def wait(self, timeout=30):
        """Until the writer thread has written everything handed over (shutdown, day change)."""
        end = time.time() + timeout
        while self.pending > 0:
            if time.time() > end:
                return False
            time.sleep(0.05)
        return True

    def flush(self, force=False):
        if not force and time.time() - self.last_flush < FLUSH_EVERY_S:
            return 0
        buf, self.buffer = self.buffer, {}
        self.last_flush = time.time()
        return self.write(buf)

    def write(self, buf):
        n = 0
        for (symbol, day), rows in list(buf.items()):
            path = self.out / symbol / f'{day}.f32'
            path.parent.mkdir(parents=True, exist_ok=True)
            if path not in self.checked:
                whole_rows(path, self.log)
                self.checked.add(path)
            with path.open('ab') as f:
                f.write(np.array(rows, DTYPE).tobytes())
            n += len(rows)
            del buf[(symbol, day)]
        self.written += n
        return n


WEIGHT_SOFT = 1500       # 22.11: no snapshot while Binance counts more than this weight this minute for the IP (bot + all)


class RestGuard:
    """22.11 (thread «Проверить запись стакана в боте»): 18:45–19:02 PC Binance answered 429, then 418 (IP ban, the bot's REST
    too) after a burst of other programs; this recorder kept asking every 10 s (56 refused snapshots), and a client that
    does not back off gets a longer ban. Now: after a 429/418 no snapshot for its Retry-After (at least 60 s, doubled while
    it repeats), and none while X-MBX-USED-WEIGHT-1M of the last answer is above WEIGHT_SOFT in the same minute — the same
    rules as book_depth.py / liq_lsr.py."""
    def __init__(self):
        self.used, self.used_at, self.hold_until, self.strikes, self.bans = 0, 0.0, 0.0, 0, 0

    def wait_s(self, now):
        if now < self.hold_until:
            return self.hold_until - now
        if self.used > WEIGHT_SOFT and int(now // 60) == int(self.used_at // 60):
            return 60 - now % 60 + 1
        return 0.0

    def ok(self, headers, now):
        self.strikes = 0
        try:
            self.used = int(headers.get('X-MBX-USED-WEIGHT-1M') or headers.get('x-mbx-used-weight-1m') or 0)
            self.used_at = now
        except (TypeError, ValueError, AttributeError):
            pass

    def refused(self, code, headers, now):
        """A 429/418 answer: hold the snapshots; returns the seconds held."""
        try:
            wait = float((headers or {}).get('Retry-After') or 60)
        except (TypeError, ValueError, AttributeError):
            wait = 60.0
        self.strikes += 1
        self.bans += code == 418
        hold = min(3600.0, max(60.0, wait) * 2 ** (self.strikes - 1))
        self.hold_until = now + hold
        return hold


def fetch_snapshot(symbol, guard=None):
    req = urllib.request.Request(REST.format(urllib.parse.quote(symbol)), headers={'User-Agent': 'vivaly-deep-book'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            if guard is not None:
                guard.ok(r.headers, time.time())
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        if guard is not None and exc.code in (418, 429):
            guard.refused(exc.code, exc.headers, time.time())
        raise


def listed_perps():
    """USDT-M perpetuals Binance trades now (exchangeInfo, weight 1); None when it cannot be asked."""
    req = urllib.request.Request('https://fapi.binance.com/fapi/v1/exchangeInfo', headers={'User-Agent': 'vivaly-deep-book'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            info = json.loads(r.read().decode())
        return {x['symbol'] for x in info.get('symbols', [])
                if x.get('status') == 'TRADING' and x.get('contractType') == 'PERPETUAL'}
    except Exception:
        return None


def fixed_coins(listed=None, bot=None, limit=FIXED_MAX, model=None):
    """The fixed coins: FIXED first, then the «Стакан v3» model's coins (`model_coins()`; `model` when given), then the bot's
    list (`universe.json`; `bot` when given) in its order, without repeats, only Latin names Binance trades now (`listed`;
    None: every name), at most `limit` (so the cap never cuts a model coin before a bot coin)."""
    out = []
    for s in list(FIXED) + list(model_coins() if model is None else model) + list(universe() if bot is None else bot):
        if s in out or not isinstance(s, str) or not s.isascii() or (listed is not None and s not in listed):
            continue
        out.append(s)
        if len(out) >= limit:
            break
    return out


def bot_port(default=8806):
    """The bot's stakan_port from its settings file (the recorder does not import the bot's settings: another process)."""
    try:
        v = json.loads((HOME / 'settings.json').read_text(encoding='utf8')).get('stakan_port')
        return int(v) if v else default
    except (OSError, ValueError, AttributeError):
        return default


def slot_layout(old, new, size=FIXED_MAX):
    """22.11: every fixed coin keeps its place (its connection) while it stays in the list. Until 22.11 the groups were
    cut from the list in its order, so one coin coming or going in the middle shifted every later coin to another
    connection: all those connections reconnected and all their books were synced again (13 coins a connection, one
    snapshot each 1.5 s). Now a gone coin frees its place and a new one takes the first free place. `old` / the result:
    a list of `size` places, a symbol or None."""
    keep = set(new)
    out = [s if s in keep else None for s in (list(old) + [None] * size)[:size]]
    have = set(s for s in out if s)
    free = (i for i, s in enumerate(out) if s is None)
    for s in new:
        if s not in have:
            i = next(free, None)
            if i is None:
                break
            out[i] = s
            have.add(s)
    return out


class Recorder:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.logf = OUT / 'recorder.log'
        self.root = data_root()                     # read once: a new place needs a restart (the watchdog does it)
        self.data = data_dir(self.root) if self.root is not None else None
        self.sampler, self.writer = Sampler(), Writer(self.data or OUT / DATA_NAME, log=self.log)
        self.fixed, self.layout, self.movers = [], [], Movers()
        self.late = 0                               # 22.11: seconds the per-second loop skipped (woke too late)
        self.movers.load(OUT / 'dynamic.json', time.time())
        self.last_t, self.progress_at = 0.0, time.time()
        self.ws_state, self.errors, self.changed = {}, {}, {}
        self.started, self.paused, self.pause_reason = time.time(), None, None
        self.day = day_of(time.time())
        self.snapshots = 0
        self.rest = RestGuard()                     # 22.11: Retry-After after 429/418, Binance's weight count
        self.listed = None
        # owner 8.11 22:50 PC «Лесенка по стакану»: every row also goes to the bot over localhost UDP (stakan.py), the
        # port from the bot's settings file (data/vivaly/settings.json: stakan_port), 8806 without it; nobody listening is fine
        self.sock, self.port, self.sent = None, bot_port(), 0
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
        except OSError as exc:
            self.errors['udp'] = f'{type(exc).__name__}: {str(exc)[:120]}'

    @property
    def symbols(self):
        return self.fixed + [s for s in self.movers.slots if s not in self.fixed]

    def log(self, text):
        try:
            with self.logf.open('a', encoding='utf8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')
        except OSError:
            pass

    def parts(self):
        """Connections per kind: FIXED_MAX fixed coins in groups of STREAMS_PER_CONNECTION (a group without coins idles until
        the bot's list grows into it), then one for the dynamic slots."""
        return -(-FIXED_MAX // STREAMS_PER_CONNECTION) + 1

    def set_fixed(self, coins):
        """The fixed coins and their places (slot_layout): a coin keeps its connection while it stays."""
        self.layout = slot_layout(getattr(self, 'layout', None) or [], coins)
        self.fixed = [s for s in self.layout if s]

    def group(self, part):
        fixed_parts = self.parts() - 1
        if part < fixed_parts:
            layout = getattr(self, 'layout', None)
            if not layout or [s for s in layout if s] != list(self.fixed):   # set directly (tests): places in list order
                layout = list(self.fixed)
            return [s for s in layout[part * STREAMS_PER_CONNECTION:(part + 1) * STREAMS_PER_CONNECTION] if s]
        return [s for s in self.movers.slots if s not in self.fixed][:STREAMS_PER_CONNECTION]

    def streams(self, kind, part):
        suffix = '@depth@500ms' if kind == 'depth' else '@aggTrade'
        return [s.lower() + suffix for s in self.group(part)]

    async def connect(self, name, url, on_data):
        """One websocket until it fails or `changed[name]` is set (then returns True)."""
        import websockets
        self.ws_state[name] = 'CONNECTING'
        self.changed[name].clear()
        async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192, max_size=2 ** 22) as ws:
            self.ws_state[name] = 'LIVE'
            self.log(f'{name}: {url[:60]}… ')
            while not self.changed[name].is_set():
                payload = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                data = payload.get('data')
                if not data:
                    if 'error' in payload:
                        self.errors[name + '.reply'] = str(payload)[:200]
                        self.log(f'{name}: reply {str(payload)[:200]}')
                    continue
                on_data(data)
        return True

    async def stream(self, kind, part):
        name = f'{kind}{part}'
        self.changed[name] = asyncio.Event()
        failures = 0
        while True:
            group = self.group(part)
            if not group:
                self.ws_state[name] = 'IDLE'
                await self.changed[name].wait()
                self.changed[name].clear()
                continue
            url = WS_URLS[(FIRST_URL.get(kind, 0) + failures // 2) % len(WS_URLS)] + '?streams=' + '/'.join(self.streams(kind, part))
            try:
                await self.connect(name, url, self.handle)
                failures = 0
                self.log(f'{name}: coins changed, reconnecting')
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors[name] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.ws_state[name] = 'DOWN'
                self.log(f'{name}: {self.errors[name]}')
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))
            if kind == 'depth':                      # events were lost (or the coins changed): sync these books again
                for s in group:
                    if s in self.sampler.books:
                        self.sampler.books[s].reset()

    async def ticker_stream(self):
        """`!miniTicker@arr`: every coin's price once a second, for picking the dynamic slots."""
        name = 'movers'
        self.changed[name] = asyncio.Event()
        failures = 0
        while True:
            url = WS_URLS[(FIRST_URL['trades'] + failures // 2) % len(WS_URLS)] + '?streams=!miniTicker@arr'
            try:
                await self.connect(name, url, lambda d: self.movers.on_ticker(d, time.time()))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors[name] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.ws_state[name] = 'DOWN'
                self.log(f'{name}: {self.errors[name]}')
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))

    def refresh_fixed(self):
        """10.11: the bot's list again; only the connections whose group changed reconnect, gone coins' books are dropped."""
        new = fixed_coins(self.listed)
        if set(new) == set(self.fixed):
            return False
        old_groups = [self.group(p) for p in range(self.parts() - 1)]
        gone = [s for s in self.fixed if s not in new]
        self.set_fixed(new)
        self.movers.fixed = set(new)
        self.movers.held = {s: t for s, t in self.movers.held.items() if s not in self.movers.fixed}
        for s in gone:
            self.sampler.books.pop(s, None)
            self.sampler.flow.pop(s, None)
            if s in self.sampler.need:
                self.sampler.need.remove(s)
        for p in range(self.parts() - 1):
            if self.group(p) != old_groups[p]:
                for kind in ('depth', 'trades'):
                    ev = self.changed.get(f'{kind}{p}')
                    if ev:
                        ev.set()
        added = [s for s in self.fixed if s not in sum(old_groups, [])]
        self.log(f'fixed coins: {len(self.fixed)} (model + bot list read again); in: {", ".join(added) or "-"}; '
                 f'out: {", ".join(gone) or "-"}')
        return True

    async def dynamic_loop(self):
        """Every DYNAMIC_EVERY_S: new dynamic slots; their connections reconnect only when the coins really changed."""
        await asyncio.sleep(60)
        universe_at = time.time()
        while True:
            if time.time() - universe_at >= UNIVERSE_EVERY_S:
                universe_at = time.time()
                self.refresh_fixed()
            before = list(self.movers.slots)
            slots = self.movers.pick(time.time())        # only listed perpetuals (movers.allowed), so no slot is lost
            self.movers.save(OUT / 'dynamic.json')
            if set(slots) != set(before):
                gone = [s for s in before if s not in slots]
                names = ', '.join('%s (%s)' % (s, self.movers.why.get(s, '')) for s in slots)   # Python 3.11 too (research VM)
                self.log(f'dynamic: {names}; out: {", ".join(gone) or "-"}')
                for s in gone:
                    self.sampler.books.pop(s, None)
                    self.sampler.flow.pop(s, None)
                    if s in self.sampler.need:
                        self.sampler.need.remove(s)
                last = self.parts() - 1
                for kind in ('depth', 'trades'):
                    ev = self.changed.get(f'{kind}{last}')
                    if ev:
                        ev.set()
            await asyncio.sleep(DYNAMIC_EVERY_S)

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
            wanted = set(self.symbols)
            while need and (self.sampler.book(need[0]).synced or need[0] not in wanted):
                need.pop(0)
            if not need:
                continue
            wait = self.rest.wait_s(time.time())
            if wait > 0:                           # 22.11: Binance refused or the IP's weight is high: hold
                await asyncio.sleep(min(wait, 30))
                continue
            sym = need.pop(0)
            b = self.sampler.book(sym)
            if not b.buffer:                       # wait for the first buffered event, then snapshot
                need.append(sym)
                continue
            try:
                snap = await asyncio.to_thread(fetch_snapshot, sym, self.rest)
            except Exception as exc:
                self.errors['rest'] = f'{sym} {type(exc).__name__}: {str(exc)[:160]}'
                held = self.rest.hold_until - time.time()
                self.log(f'snapshot {sym}: {self.errors["rest"]}' + (f'; snapshots held {held:.0f} s' if held > 0 else ''))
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
            if self.last_t and t - self.last_t > 1:       # 22.11: the loop woke too late, these seconds have no row
                skipped = int(t - self.last_t - 1)
                self.late += skipped
                if skipped >= LATE_LOG_S:
                    self.log(f'loop late: {skipped} s without rows (CPU or a blocked loop)')
            self.last_t = t
            if self.disk_low():
                self.sampler.flow.clear()
                self.writer.buffer.clear()
                continue
            for s in self.symbols:
                r = self.sampler.row(s, t)
                if r is not None:
                    self.writer.add(s, r)
                    self.publish(s, r)
            self.writer.hand_over()                # 22.11: written by the writer thread, the loop never waits for the drive
            if self.writer.done_at and self.writer.done_at > self.progress_at:
                self.progress_at = self.writer.done_at
            if self.writer.error:
                self.errors['write'] = self.writer.error
            n += 1
            if n % 60 == 0:
                for b in self.sampler.books.values():
                    if b.synced and b.bids and b.asks:
                        b.prune((max(b.bids) + min(b.asks)) / 2)
            day = day_of(t)
            if day != self.day:
                old, self.day = self.day, day
                self.writer.hand_over(force=True)

                def compress(old=old):
                    self.writer.wait(300)          # yesterday's last rows are on the drive first
                    self.log(f'compressed {old}: {compress_day(old, self.writer.out, self.log)} files')
                threading.Thread(target=compress, daemon=True).start()

    def publish(self, symbol, row):
        """The row to the bot (stakan.py) over UDP; a bot that is not running just drops it."""
        if self.sock is None:
            return
        try:
            self.sock.sendto(MAGIC + symbol.encode() + b'\n' + row.tobytes(), ('127.0.0.1', self.port))
            self.sent += 1
        except OSError:
            pass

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
        """True while nothing can be written: too little free space, or the recordings folder is not there (4.11)."""
        why = storage_problem(self.root, DISK_MIN_GB)
        if why and not self.paused:
            self.paused = time.time()
            self.log(f'paused: {why}')
        elif not why and self.paused:
            self.paused = None
            self.log('resumed: storage ok')
        self.pause_reason = why
        return bool(why)

    async def status_loop(self):
        last = dict(self.sampler.counts)
        while True:
            await asyncio.sleep(STATUS_EVERY_S)
            c = dict(self.sampler.counts)
            rate = {k: round((c[k] - last[k]) / STATUS_EVERY_S, 1) for k in c}
            last = c
            now = time.time()
            syms = self.symbols
            fresh = sum(1 for s in syms if (b := self.sampler.books.get(s)) and b.synced and now - b.got <= BOOK_STALE_S)
            status = dict(t=now, started=self.started, pid=os.getpid(), coins=len(syms), fixed=len(self.fixed),
                          dynamic={s: self.movers.why.get(s, '') for s in syms if s not in self.fixed},
                          fresh_books=fresh, last_write=self.progress_at, per_second=rate, totals=c,
                          snapshots=self.snapshots, waiting_sync=list(self.sampler.need), written=self.writer.written,
                          ws=dict(self.ws_state), errors=dict(self.errors), paused=self.paused,
                          paused_reason=self.pause_reason, day=self.day,
                          data_dir=str(self.data) if self.data else None, disk_free_gb=free_gb(self.root),
                          udp=dict(port=self.port, sent=self.sent),      # 8.11: rows sent to the bot (stakan.py)
                          late_s=self.late, rest=dict(used_1m=self.rest.used, held_s=max(0, round(self.rest.hold_until - now)),
                                                      bans=self.rest.bans), writer=dict(pending=self.writer.pending, slow=self.writer.slow,
                                                        error=self.writer.error),          # 22.11
                          model=dict(coins=len(model := model_coins(self.root)),
                                     missing=[x for x in model if x not in self.fixed]))
            tmp = OUT / 'status.tmp'
            try:
                tmp.write_text(json.dumps(status), encoding='utf8')
                tmp.replace(OUT / 'status.json')
            except OSError:
                pass

    async def run(self):
        self.listed = await asyncio.to_thread(listed_perps)
        self.set_fixed(fixed_coins(self.listed))
        self.movers.fixed = set(self.fixed)
        self.movers.held = {s: t for s, t in self.movers.held.items() if s not in self.movers.fixed}
        self.movers.slots = [s for s in self.movers.slots if s not in self.movers.fixed]
        model = model_coins(self.root)
        missing = [s for s in model if s not in self.fixed]
        self.log(f'model «Стакан v3»: {len(model)} coins, {len(model) - len(missing)} fixed'
                 + (f', not recorded (not listed / no room): {", ".join(missing)}' if missing else ''))
        self.movers.allowed = self.listed
        if self.listed:
            self.movers.slots = [s for s in self.movers.slots if s in self.listed]
        skipped = [s for s in FIXED if s not in self.fixed]
        if skipped:
            self.log(f'not listed on Binance futures, skipped: {", ".join(skipped)}')
        tasks = [self.stream(kind, part) for kind in ('depth', 'trades') for part in range(self.parts())]
        self.log(f'start: {len(self.fixed)} fixed (FIXED + model + the bot list) + {N_DYNAMIC} dynamic coins, {len(tasks) + 1} connections, '
                 f'files in {self.data}')
        today = self.day
        if not storage_problem(self.root, DISK_MIN_GB):
            out = self.writer.out
            threading.Thread(target=lambda: [self.log(f'compressed {d} (left from before the start): {compress_day(d, out, self.log)} files')
                                             for d in sorted({f.stem for f in out.glob('*/*.f32') if f.stem < today})],
                             daemon=True).start()
        threading.Thread(target=self.stall_guard, daemon=True).start()
        await asyncio.gather(*tasks, self.ticker_stream(), self.dynamic_loop(), self.snapshot_loop(),
                             self.sample_loop(), self.status_loop())


def main():
    from .procs import recorder_priority
    recorder_priority()          # 22.11: above normal, not the scheduled task's below normal
    with Lock(OUT / 'recorder.lock'):
        rec = Recorder()
        try:
            asyncio.run(rec.run())
        finally:
            rec.writer.wait(30)
            rec.writer.flush(force=True)


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] not in ('run',):
        print(__doc__)
    else:
        main()
