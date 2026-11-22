"""Order book depth ±0.2/1/2/3/4/5 % of every coin of the bot's list every 30 s, in the Binance archive «bookDepth»
format (owner 6.11.2026: the book-thinning lead of the levels research needs this snapshot live for all coins).

Why: the levels research (thread «LightGBM на уровнях», addendum 6–7) found that v5т entries where the book on the side
the price has to travel to THINNED over the last 5–30 minutes did much better. It used the public archive
`data.binance.vision/.../bookDepth/` (sum of resting orders within ±X % of the price every ~30 s). The archive comes a day
late; the bot's own recorders keep 10 levels (book_recorder.py, all coins) or the full book of only ~50 coins
(deep_book.py). This process writes the same numbers itself for all coins of `universe.json`, so research can compare
them with the archive and a later strategy can read the last 30 minutes live (`recent()`).

How the book is kept (no REST polling): the diff stream `<coin>@depth@500ms` + one REST snapshot
`/fapi/v1/depth?limit=1000` per coin at start and after a gap (same Binance «local order book» recipe as deep_book.py,
its `Book` class). A REST poll of all ~100 coins every 30 s would cost ~3 900 weight a minute (limit 2 400 per IP shared
with the bot, which keeps itself below 900); this way only re-syncs cost weight: one snapshot every SNAPSHOT_GAP_S
(weight 20, at most 400 a minute), and none while Binance reports more than WEIGHT_SOFT used this minute
(`X-MBX-USED-WEIGHT-1M` of each answer). A 429/418 answer pauses snapshots for its Retry-After.

Rows (every 30 s at :00 and :30 UTC, one CSV per coin and UTC day,
`<recordings dir>/book_depth/<COIN>/<COIN>-bookDepth-<day>.csv`; without recordings.json `data/vivaly/book_depth/`):
    timestamp,percentage,depth,notional,full
    2026-11-06 13:00:00,-5.00,29418596.4,36211832.64,1
    ...  (12 lines a snapshot: -5 -4 -3 -2 -1 -0.20 0.20 1 2 3 4 5)
The first four columns are the archive's: `depth` = coins, `notional` = USDT resting from the mid price up to that
percentage (cumulative, minus = bids). `full` (not in the archive) = 1 when the known book reaches that far: the REST
snapshot holds 1000 levels, on BTC/ETH that is a fraction of a percent, so far levels there show up only once they
change and those sums are too small (0). Research scripts written for the archive read these files as they are
(pandas by column name). Yesterday's files are gzipped at day change (`.csv.gz`). ~170 MB a day raw for ~100 coins,
~35 MB gzipped.

Lock, status.json and recorder.log stay in `data/vivaly/book_depth/` on C (the watchdog, scripts/restart_helper.py,
keeps the process alive as «depth»). Stops writing below DISK_MIN_GB free or when the recordings folder is missing; ends
itself after STALL_EXIT_S without a row. The trading bot does not read these files yet.
"""
import asyncio
import gzip
import json
import os
import shutil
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
from .deep_book import Book

OUT = HOME / 'book_depth'        # lock, status.json, recorder.log (always on C)
DATA_NAME = 'book_depth'
PCTS = (-5.0, -4.0, -3.0, -2.0, -1.0, -0.2, 0.2, 1.0, 2.0, 3.0, 4.0, 5.0)   # the archive's percentages
HEADER = 'timestamp,percentage,depth,notional,full\n'
EVERY_S = 30                     # the archive's step (rows at :00 and :30)
KEEP_PCT = 7.0                   # levels further than this from the mid are forgotten (memory)
SNAPSHOT_LIMIT = 1000
REST = 'https://fapi.binance.com/fapi/v1/depth?symbol={}&limit=%d' % SNAPSHOT_LIMIT
SNAPSHOT_GAP_S = 3.0             # weight 20 each: at most 400 a minute of the 2 400 per IP
FAST_GAP_S = 1.0                 # after a reconnect: one a second while the whole IP used less than WEIGHT_FAST this minute
WEIGHT_FAST = 1000               # (owner 8.11: 94 coins at 3 s left a 4–5 min hole after every drop)
WEIGHT_SOFT = 1300               # Binance says more than this was used this minute (bot + recorders): wait for the next one
STREAMS_PER_CONNECTION = 25
UNIVERSE_EVERY_S = 600
BOOK_STALE_S = 60.0              # @depth@500ms is silent while nothing changes: a quiet coin is not a lost one
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
STALL_EXIT_S = 600


def data_dir(root=...):
    """Where the day files are: `<recordings dir>/book_depth`, `data/vivaly/book_depth` without recordings.json,
    None when recordings.json is broken."""
    root = data_root() if root is ... else root
    if root is None:
        return None
    return root / DATA_NAME


def file_of(symbol, day, out=None):
    return (out or data_dir() or OUT) / symbol / f'{symbol}-bookDepth-{day}.csv'


def depth_lines(book, t):
    """The 12 CSV lines of one snapshot of `book` (deep_book.Book) at second `t`, or [] without a usable book."""
    if not book.synced or not book.bids or not book.asks:
        return []
    best_bid, best_ask = max(book.bids), min(book.asks)
    mid = (best_bid + best_ask) / 2
    bp = np.fromiter(book.bids.keys(), float, len(book.bids))
    bq = np.fromiter(book.bids.values(), float, len(book.bids))
    ap = np.fromiter(book.asks.keys(), float, len(book.asks))
    aq = np.fromiter(book.asks.values(), float, len(book.asks))
    stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(t))
    out = []
    for pct in PCTS:
        edge = mid * (1 + pct / 100)
        if pct < 0:
            m = bp >= edge
            p, q = bp[m], bq[m]
            full = book.cover_bid is not None and book.cover_bid <= edge
        else:
            m = ap <= edge
            p, q = ap[m], aq[m]
            full = book.cover_ask is not None and book.cover_ask >= edge
        out.append(f'{stamp},{pct:.2f},{q.sum():.10g},{(p * q).sum():.10g},{int(full)}\n')
    return out


def whole_lines(path, log=None):
    """Cuts a file back to its last complete line (a crash in the middle of a write). Returns the bytes cut."""
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    if not size:
        return 0
    with path.open('r+b') as f:
        f.seek(max(0, size - 4096))
        tail = f.read()
        if tail.endswith(b'\n'):
            return 0
        k = tail.rfind(b'\n')
        keep = size - len(tail) + k + 1 if k >= 0 else 0
        f.truncate(keep)
    if log:
        log(f'{path.parent.name}/{path.name}: cut {size - keep} bytes of a half-written line')
    return size - keep


def compress_day(day, out, log=None):
    """Gzips every coin file of `day`; the .csv goes only after its .gz is complete, an old .gz is never overwritten."""
    n = 0
    for f in sorted(out.glob(f'*/*-bookDepth-{day}.csv')):
        gz, k = f.with_name(f.name + '.gz'), 2
        while gz.exists():
            gz, k = f.with_name(f'{f.stem}.{k}.csv.gz'), k + 1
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


def read(path):
    """One coin-day file (plain or .gz) as numpy arrays: t (unix seconds), pct, depth, notional, full."""
    path = Path(path)
    raw = gzip.open(path, 'rt', encoding='utf8').read() if path.suffix == '.gz' else path.read_text(encoding='utf8')
    return parse(raw)


def parse(text):
    import calendar
    t, pct, dep, notional, full = [], [], [], [], []
    stamps = {}
    for line in text.splitlines():
        parts = line.split(',')
        if len(parts) < 4 or parts[0] == 'timestamp':
            continue
        try:
            s = parts[0]
            if s not in stamps:
                stamps[s] = calendar.timegm(time.strptime(s, '%Y-%m-%d %H:%M:%S'))
            t.append(stamps[s])
            pct.append(float(parts[1]))
            dep.append(float(parts[2]))
            notional.append(float(parts[3]))
            full.append(int(parts[4]) if len(parts) > 4 else 1)
        except ValueError:
            continue
    return dict(t=np.array(t, float), pct=np.array(pct, float), depth=np.array(dep, float),
                notional=np.array(notional, float), full=np.array(full, np.int8))


def recent(symbol, seconds=1800, now=None, out=None):
    """The last `seconds` of one coin for a live rule: {pct: (t[], notional[], full[])}, oldest first. Reads only the
    tail of today's file (and yesterday's right after midnight)."""
    now = time.time() if now is None else now
    since = now - seconds
    out = out or data_dir() or OUT
    texts = []
    for day in sorted({day_of(since), day_of(now)}):
        f = file_of(symbol, day, out)
        if f.exists():
            want = int(seconds / EVERY_S + 2) * len(PCTS) * 64
            with f.open('rb') as fh:
                size = fh.seek(0, 2)
                fh.seek(max(0, size - want))
                text = fh.read().decode('utf8', 'replace')
            if size > want:
                text = text.split('\n', 1)[-1]           # the first line read is cut
            texts.append(text if text.endswith('\n') or not text else text[:text.rfind('\n') + 1])
        else:
            gz = f.with_name(f.name + '.gz')
            if gz.exists():
                texts.append(gzip.open(gz, 'rt', encoding='utf8').read())
    d = parse(''.join(texts))
    m = d['t'] >= since
    res = {}
    for pct in PCTS:
        k = m & np.isclose(d['pct'], pct)
        res[pct] = (d['t'][k], d['notional'][k], d['full'][k])
    return res


class Snapshots:
    """REST snapshots with Binance's own weight count: `wait_s()` says how long to hold the next one."""
    def __init__(self):
        self.used = 0          # X-MBX-USED-WEIGHT-1M of the last answer
        self.used_at = 0.0
        self.hold_until = 0.0  # after a 429/418
        self.count = 0

    def wait_s(self, now):
        if now < self.hold_until:
            return self.hold_until - now
        if self.used > WEIGHT_SOFT and int(now // 60) == int(self.used_at // 60):
            return 60 - now % 60 + 1          # the weight counter starts again with the next minute
        return 0.0

    def gap_s(self, now):
        """Pause before the next snapshot: short while this minute's weight (bot + recorders) is low."""
        if self.used < WEIGHT_FAST or int(now // 60) != int(self.used_at // 60):
            return FAST_GAP_S
        return SNAPSHOT_GAP_S

    def note(self, headers, now):
        try:
            self.used = int(headers.get('X-MBX-USED-WEIGHT-1M') or headers.get('x-mbx-used-weight-1m') or 0)
            self.used_at = now
        except (TypeError, ValueError):
            pass

    def fetch(self, symbol):
        req = urllib.request.Request(REST.format(urllib.parse.quote(symbol)), headers={'User-Agent': 'vivaly-book-depth'})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                self.note(r.headers, time.time())
                self.count += 1
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code in (418, 429):
                try:
                    wait = float(exc.headers.get('Retry-After') or 60)
                except (TypeError, ValueError):
                    wait = 60.0
                self.hold_until = time.time() + max(60.0, wait)
            raise


def start_book(book, snap, now):
    """deep_book.Book.on_snapshot plus: a side with fewer than SNAPSHOT_LIMIT levels is the whole side (full to 5 %)."""
    ok = book.on_snapshot(snap, now)
    if len(snap.get('bids', [])) < SNAPSHOT_LIMIT:
        book.cover_bid = 0.0
    if len(snap.get('asks', [])) < SNAPSHOT_LIMIT:
        book.cover_ask = float('inf')
    return ok


def prune(book):
    if book.synced and book.bids and book.asks:
        mid = (max(book.bids) + min(book.asks)) / 2
        lo, hi = mid * (1 - KEEP_PCT / 100), mid * (1 + KEEP_PCT / 100)
        book.bids = {p: q for p, q in book.bids.items() if p >= lo}
        book.asks = {p: q for p, q in book.asks.items() if p <= hi}


class Recorder:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.logf = OUT / 'recorder.log'
        self.root = data_root()                     # read once: a new place needs a restart (the watchdog does it)
        self.data = data_dir(self.root)
        self.out = self.data or OUT / DATA_NAME
        self.books, self.need = {}, []
        self.rest = Snapshots()
        self.symbols, self.symbols_at = [], 0.0
        self.groups = {}
        self.slot = {}                              # coin -> its connection; a coin keeps it while it stays in the list
        self.n_parts = 0
        self.counts = dict(depth=0, lines=0, gaps=0, skipped=0)
        self.checked = set()
        self.last_t, self.progress_at, self.written = 0.0, time.time(), 0
        self.ws_state, self.errors, self.changed = {}, {}, {}
        self.started, self.paused, self.pause_reason = time.time(), None, None
        self.day = day_of(time.time())
        self.coverage = {}

    def log(self, text):
        try:
            with self.logf.open('a', encoding='utf8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')
        except OSError:
            pass

    def book(self, symbol):
        return self.books.setdefault(symbol, Book())

    # -- coins and connections
    def group(self, part):
        return [s for s in self.symbols if self.slot.get(s) == part]

    def parts(self):
        if not self.n_parts:                    # fixed once the streams run: one spare connection for list growth
            return max(1, -(-len(self.symbols) // STREAMS_PER_CONNECTION)) + 1
        return self.n_parts

    def place(self):
        """Coins that left free their place, new ones take a free place: the others never move to another connection
        (owner 8.11: a shifted list made every connection resync all its books)."""
        wanted = set(self.symbols)
        self.slot = {s: p for s, p in self.slot.items() if s in wanted}
        used = {p: 0 for p in range(self.parts())}
        for p in self.slot.values():
            used[p] = used.get(p, 0) + 1
        for s in self.symbols:
            if s in self.slot:
                continue
            free = [p for p in sorted(used) if used[p] < STREAMS_PER_CONNECTION]
            if not free:
                self.log(f'{s}: no free connection, not recorded until a restart')
                continue
            self.slot[s] = free[0]
            used[free[0]] += 1

    def refresh_symbols(self, force=False):
        now = time.time()
        if not force and now - self.symbols_at < UNIVERSE_EVERY_S:
            return
        self.symbols_at = now
        new = [s for s in universe() if s.isascii()]
        if new and new != self.symbols:
            self.log(f'coins: {len(new)} (was {len(self.symbols)})')
            self.symbols = new
            self.place()
            for s in [s for s in self.books if s not in self.slot]:
                self.books.pop(s, None)
            for name, ev in self.changed.items():             # only connections whose coins changed (un)subscribe
                part = int(name[5:])
                if self.groups.get(part) != self.group(part):
                    ev.set()

    async def stream(self, part):
        import websockets
        name = f'depth{part}'
        self.changed[name] = asyncio.Event()
        failures = 0
        while True:
            group = self.group(part)
            self.groups[part] = group
            if not group:
                self.ws_state[name] = 'IDLE'
                await self.changed[name].wait()
                self.changed[name].clear()
                continue
            url = (WS_URLS[(FIRST_URL['depth'] + failures // 2) % len(WS_URLS)] + '?streams='
                   + '/'.join(s.lower() + '@depth@500ms' for s in group))
            try:
                self.ws_state[name] = 'CONNECTING'
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192, max_size=2 ** 22) as ws:
                    self.ws_state[name] = 'LIVE'
                    self.log(f'{name}: {len(group)} coins')
                    msg_id = 0
                    while True:
                        if self.changed[name].is_set():           # the coin list changed: (un)subscribe on the same
                            self.changed[name].clear()            # connection, the other coins keep their books
                            now = self.group(part)
                            if not now:
                                break
                            gone = [s for s in group if s not in now]
                            add = [s for s in now if s not in group]
                            for method, coins in (('UNSUBSCRIBE', gone), ('SUBSCRIBE', add)):
                                if coins:
                                    msg_id += 1
                                    await ws.send(json.dumps(dict(method=method, id=msg_id,
                                                                  params=[s.lower() + '@depth@500ms' for s in coins])))
                            group = self.groups[part] = now
                            self.log(f'{name}: +{len(add)} -{len(gone)} coins on the same connection')
                        payload = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                        data = payload.get('data')
                        if not data:
                            if 'error' in payload:
                                self.errors[name + '.reply'] = str(payload)[:200]
                                self.log(f'{name}: reply {str(payload)[:200]}')
                            continue
                        failures = 0
                        self.on_depth(data)
                self.log(f'{name}: no coins left')
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors[name] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.ws_state[name] = 'DOWN'
                self.log(f'{name}: {self.errors[name]}')
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))
            for s in group:                              # events were lost: these books sync again
                if s in self.books:
                    self.books[s].reset()

    def on_depth(self, data):
        symbol = data.get('s')
        if data.get('e') != 'depthUpdate' or symbol not in self.slot:     # late events of an unsubscribed coin
            return
        self.counts['depth'] += 1
        b = self.book(symbol)
        if b.on_event(data, time.time()) == 'gap':
            self.counts['gaps'] += 1
        if not b.synced and symbol not in self.need:
            self.need.append(symbol)

    async def snapshot_loop(self):
        """One REST snapshot at a time for the coins that need one, within Binance's weight."""
        while True:
            await asyncio.sleep(self.rest.gap_s(time.time()))
            wait = self.rest.wait_s(time.time())
            if wait:
                await asyncio.sleep(wait)
                continue
            wanted = set(self.symbols)
            while self.need and (self.book(self.need[0]).synced or self.need[0] not in wanted):
                self.need.pop(0)
            if not self.need:
                continue
            sym = self.need.pop(0)
            b = self.book(sym)
            if not b.buffer:                             # wait for the first buffered event, then snapshot
                self.again(sym)
                continue
            try:
                snap = await asyncio.to_thread(self.rest.fetch, sym)
            except Exception as exc:
                self.errors['rest'] = f'{sym} {type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'snapshot {sym}: {self.errors["rest"]}')
                self.again(sym)
                await asyncio.sleep(10)
                continue
            if not start_book(b, snap, time.time()):
                self.again(sym)

    def again(self, sym):
        if sym not in self.need:                         # the stream may have queued it while the snapshot ran
            self.need.append(sym)

    # -- every 30 s
    def write(self, t):
        """Appends the snapshot of second `t` of every coin with a usable book. Returns the coins written."""
        n, day, cover = 0, day_of(t), {}
        for s in self.symbols:
            b = self.books.get(s)
            if not b or not b.synced or t - b.got > BOOK_STALE_S:
                self.counts['skipped'] += 1
                continue
            lines = depth_lines(b, t)
            if not lines:
                self.counts['skipped'] += 1
                continue
            path = file_of(s, day, self.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path not in self.checked:
                whole_lines(path, self.log)
                self.checked.add(path)
            new = not path.exists() or path.stat().st_size == 0
            with path.open('a', encoding='utf8', newline='\n') as f:
                f.write((HEADER if new else '') + ''.join(lines))
            cover[s] = [ln.rsplit(',', 1)[1].strip() == '1' for ln in lines]
            n += 1
            self.counts['lines'] += len(lines)
        self.written += n
        self.coverage = cover
        return n

    async def sample_loop(self):
        k = 0
        while True:
            await asyncio.sleep(1 - (time.time() % 1))
            t = float(int(time.time()))
            if t <= self.last_t:
                continue
            self.last_t = t
            self.refresh_symbols()
            k += 1
            if k % 60 == 0:
                for b in self.books.values():
                    prune(b)
            if int(t) % EVERY_S:
                continue
            if self.disk_low():
                continue
            try:
                if self.write(t) or not self.symbols:
                    self.progress_at = time.time()
            except OSError as exc:                  # the drive went away in the middle of a write: pause, keep running
                self.errors['write'] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'write: {self.errors["write"]}')
                continue
            day = day_of(t)
            if day != self.day:
                old, self.day = self.day, day
                threading.Thread(target=lambda: self.log(f'compressed {old}: {compress_day(old, self.out, self.log)} files'),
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
        why = storage_problem(self.root, DISK_MIN_GB)
        if why and not self.paused:
            self.paused = time.time()
            self.log(f'paused: {why}')
        elif not why and self.paused:
            self.paused = None
            self.log('resumed: storage ok')
        self.pause_reason = why
        return bool(why)

    def status(self, now):
        fresh = sum(1 for s in self.symbols if (b := self.books.get(s)) and b.synced and now - b.got <= BOOK_STALE_S)
        i1 = PCTS.index(1.0)
        full1 = sum(1 for c in self.coverage.values() if c[i1] and c[PCTS.index(-1.0)])
        full5 = sum(1 for c in self.coverage.values() if c[0] and c[-1])
        return dict(t=now, started=self.started, pid=os.getpid(), coins=len(self.symbols), fresh_books=fresh,
                    last_write=self.progress_at, written=self.written, full_1pct=full1, full_5pct=full5,
                    totals=dict(self.counts), snapshots=self.rest.count, used_weight_1m=self.rest.used,
                    waiting_sync=len(self.need), ws=dict(self.ws_state), errors=dict(self.errors),
                    paused=self.paused, paused_reason=self.pause_reason, day=self.day,
                    data_dir=str(self.data) if self.data else None, disk_free_gb=free_gb(self.root))

    async def status_loop(self):
        while True:
            await asyncio.sleep(STATUS_EVERY_S)
            tmp = OUT / 'status.tmp'
            try:
                tmp.write_text(json.dumps(self.status(time.time())), encoding='utf8')
                tmp.replace(OUT / 'status.json')
            except OSError:
                pass

    async def run(self):
        self.refresh_symbols(force=True)
        self.n_parts = self.parts()
        tasks = [self.stream(part) for part in range(self.n_parts)]
        self.log(f'start: {len(self.symbols)} coins, {len(tasks)} connections, files in {self.data}')
        today = self.day
        if not storage_problem(self.root, DISK_MIN_GB):
            out = self.out
            threading.Thread(target=lambda: [self.log(f'compressed {d} (left from before the start): {compress_day(d, out, self.log)} files')
                                             for d in sorted({f.name[-14:-4] for f in out.glob('*/*-bookDepth-*.csv')
                                                              if f.name[-14:-4] < today})],
                             daemon=True).start()
        threading.Thread(target=self.stall_guard, daemon=True).start()
        await asyncio.gather(*tasks, self.snapshot_loop(), self.sample_loop(), self.status_loop())


def main():
    from .procs import recorder_priority
    recorder_priority()          # 22.11: above normal, not the scheduled task's below normal
    with Lock(OUT / 'recorder.lock'):
        asyncio.run(Recorder().run())


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] not in ('run',):
        print(__doc__)
    else:
        main()
