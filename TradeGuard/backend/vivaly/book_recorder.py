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

Where the day files go (owner 4.11.2026: «записи на диск E, VivaBook»): `data/vivaly/recordings.json` = {"dir": "E:\\VivaBook"}
puts them in `<dir>/book/<COIN>/` (the full book recorder: `<dir>/deep_book_15/`); without the file they stay in
`data/vivaly/book/` as before. The lock, status.json and recorder.log always stay in `data/vivaly/book/` on C, so the watchdog
sees the recorder even when the other drive is gone. A missing folder (or a broken recordings.json) pauses the recording
with a warning in health.json; it never falls back to C and never creates the folder itself. Research reads the place with
`data_root()` / `path_of()`.

Safeguards (1.11 evening check): a file cut in the middle of a row (power cut, process killed while writing) is cut back
to whole rows before the next append, so later rows of that day stay readable; days left uncompressed because the recorder
was not running at midnight are gzipped at the next start; an existing .gz is never overwritten (a second part gets its
own name); the process ends itself when nothing was written for STALL_EXIT_S (hung connections), and the watchdog starts
it again.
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

OUT = HOME / 'book'               # lock, status.json, recorder.log (always on C)
SETTING = HOME / 'recordings.json'
LEVELS = 10
DTYPE = np.dtype([('t', '<f8'), ('mid', '<f8'), ('bid_bps', '<f4', LEVELS), ('bid_usdt', '<f4', LEVELS),
                  ('ask_bps', '<f4', LEVELS), ('ask_usdt', '<f4', LEVELS), ('buy_usdt', '<f4'), ('sell_usdt', '<f4'),
                  ('trades', '<f4'), ('last', '<f8'), ('book_age_ms', '<f4')])
FIELDS = list(DTYPE.names)
# 1.11 evening: with 97 coins on one connection per kind the owner's PC logged a keepalive ping timeout every few minutes
# (seconds lost each time, 17 % of coin-seconds dropped as stale); the bot's own feed had the same with 200 streams on one
# connection (27.10, PR #124) and spreading them fixed it. 25 streams each: 4 + 1 spare connections per kind.
STREAMS_PER_CONNECTION = 25
BOOK_STALE_S = 5.0               # a book older than this is not written (connection gap)
UNIVERSE_EVERY_S = 600
FLUSH_EVERY_S = 10
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
STALL_EXIT_S = 600               # no row written this long (coins known, disk ok): exit, the watchdog starts a new process
WS_URLS = ['wss://fstream.binance.com/stream', 'wss://fstream.binance.com/market/stream']
# 1.11 22:45 PC on the owner's PC: aggTrade on /stream stays silent (TimeoutError after 30 s, twice, ~1 min lost on every
# reconnect), /market/stream delivers it; the order book comes on /stream. Each kind starts on the address that works.
FIRST_URL = dict(depth=0, trades=1)


def universe():
    """The bot's current coin list (universe.json written by the engine); [] when there is none yet."""
    try:
        return list(json.loads((HOME / 'universe.json').read_text(encoding='utf8')).get('symbols') or [])
    except (OSError, ValueError):
        return []


def data_root(setting=None):
    """The folder that holds the recordings: `dir` of recordings.json, HOME without the file, None when the file is broken."""
    setting = setting or SETTING
    if not setting.exists():
        return HOME
    try:
        d = json.loads(setting.read_text(encoding='utf-8-sig')).get('dir')
    except (OSError, ValueError, AttributeError):
        return None
    return Path(d) if isinstance(d, str) and d.strip() else None


def storage_problem(root, min_gb=None):
    """None when rows can be written under `root`, else the reason in Russian for status.json / health.json."""
    min_gb = DISK_MIN_GB if min_gb is None else min_gb
    if root is None:
        return 'испорчен файл настройки recordings.json'
    if root != HOME and not root.is_dir():
        return f'нет папки записей {root}'
    try:
        free = shutil.disk_usage(root).free / 1e9
    except OSError:
        return f'нет доступа к папке записей {root}'
    if free < min_gb:
        return f'мало места на диске ({free:.0f} ГБ)'
    return None


def free_gb(root):
    try:
        return round(shutil.disk_usage(root).free / 1e9, 1)
    except (OSError, TypeError):
        return None


def day_of(t):
    return time.strftime('%Y-%m-%d', time.gmtime(t))


def book_dir(root=...):
    """Where the per-second day files are: `<recordings dir>/book`, OUT without recordings.json, None if it is broken."""
    root = data_root() if root is ... else root
    if root is None:
        return None
    return OUT if root == HOME else root / 'book'


def path_of(symbol, day):
    return (book_dir() or OUT) / symbol / f'{day}.f32'


def read(path):
    """Rows of one coin-day file (plain or gzipped) as a numpy structured array of DTYPE."""
    path = Path(path)
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return np.frombuffer(raw[:len(raw) - len(raw) % DTYPE.itemsize], dtype=DTYPE)


def free_gz(f):
    """The .gz name for `f` that does not overwrite an earlier one: <day>.f32.gz, else <day>.2.f32.gz, ..."""
    gz = f.with_suffix('.f32.gz')
    k = 2
    while gz.exists():
        gz = f.with_name(f'{f.stem}.{k}.f32.gz')
        k += 1
    return gz


def compress_day(day, log=None, out=None):
    """Gzips every coin file of `day` (yesterday's at day change); a file is replaced only after its .gz is complete."""
    n = 0
    for f in sorted((out or OUT).glob(f'*/{day}.f32')):
        gz = free_gz(f)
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


def compress_old(today, log=None, out=None):
    """Gzips the plain files of every day before `today` (the recorder was not running at that midnight)."""
    days = sorted({f.stem for f in (out or OUT).glob('*/*.f32') if f.stem < today})
    return {d: compress_day(d, log, out) for d in days}


def whole_rows(path, log=None):
    """Cuts a file back to whole rows (a crash in the middle of a write left a part of a row): without it every row
    appended after it would be read shifted. Returns the bytes cut."""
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
            if path not in self.checked:          # first append of this process to the file
                whole_rows(path, self.log)
                self.checked.add(path)
            with path.open('ab') as f:
                f.write(np.array(rows, DTYPE).tobytes())
            n += len(rows)
            del self.buffer[(symbol, day)]
        self.last_flush = time.time()
        self.written += n
        return n


class Recorder:
    def __init__(self):
        self.root = data_root()                       # read once: a new place needs a restart (the watchdog does it)
        self.data = book_dir(self.root)
        self.sampler, self.writer = Sampler(), Writer(out=self.data or OUT, log=self.log)
        self.pause_reason = None
        self.symbols, self.symbols_at, self.last_t = [], 0.0, 0.0
        self.progress_at = time.time()     # last time rows were written (or nothing was expected)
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
        """One websocket connection with its streams in the URL (`/stream?streams=a/b/c`); reconnects when the coin list
        changes or on errors. (1.11: SUBSCRIBE messages left the trade stream silent on the owner's PC, the URL form is the documented default.)"""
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
            url = WS_URLS[(FIRST_URL.get(kind, 0) + failures // 2) % len(WS_URLS)] + '?streams=' + '/'.join(want)
            try:
                self.ws_state[name] = 'CONNECTING'
                self.changed[name].clear()
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192, max_size=2 ** 20) as ws:
                    self.ws_state[name] = 'LIVE'
                    self.log(f'{name}: {url[:60]}… {len(want)} streams')
                    replies = 0
                    while not self.changed[name].is_set():
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        payload = json.loads(raw)
                        data = payload.get('data')
                        if not data:
                            replies += 1                                   # errors and other replies: the first few go to the log
                            if 'error' in payload:
                                self.errors[name + '.reply'] = str(payload)[:200]
                            if replies <= 4 or 'error' in payload:
                                self.log(f'{name}: reply {raw[:200]}')
                            continue
                        failures = 0
                        self.handle(data)
                self.log(f'{name}: coin list changed, reconnecting')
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
            if t <= self.last_t:            # woke a hair early: this second is done already
                continue
            self.last_t = t
            self.refresh_symbols()
            if self.disk_low():
                self.sampler.flow.clear()
                self.writer.buffer.clear()
                continue
            for s in self.symbols:
                r = self.sampler.row(s, t)
                if r is not None:
                    self.writer.add(s, r)
            try:
                if self.writer.flush() or not self.symbols:
                    self.progress_at = time.time()
            except OSError as exc:                # the drive went away in the middle of a write: pause, keep running
                self.writer.buffer.clear()
                self.errors['write'] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'write: {self.errors["write"]}')
                continue
            day = day_of(t)
            if day != self.day:
                old, self.day = self.day, day
                try:
                    self.writer.flush(force=True)
                except OSError:
                    self.writer.buffer.clear()
                threading.Thread(target=lambda: self.log(f'compressed {old}: {compress_day(old, self.log, self.writer.out)} files'),
                                 daemon=True).start()

    def stall_guard(self):
        """A thread (it works even when the event loop hangs): nothing written for STALL_EXIT_S while coins are known and
        the disk is fine -> the process ends; the watchdog sees the free lock and starts a new one within 2 minutes."""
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
        why = storage_problem(self.root)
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
            fresh = sum(1 for s in self.symbols if (b := self.sampler.book.get(s)) and time.time() - b[0] <= BOOK_STALE_S)
            status = dict(t=time.time(), started=self.started, pid=os.getpid(), coins=len(self.symbols), fresh_books=fresh,
                          last_write=self.progress_at,
                          per_second=rate, totals=c, written=self.writer.written, ws=dict(self.ws_state),
                          errors=dict(self.errors), paused=self.paused, paused_reason=self.pause_reason, day=self.day,
                          data_dir=str(self.data) if self.data else None, disk_free_gb=free_gb(self.root))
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
        self.log(f'start: {len(self.symbols)} coins, {len(tasks)} connections, files in {self.data}')
        today = self.day
        if not storage_problem(self.root):
            threading.Thread(target=lambda: [self.log(f'compressed {d} (left from before the start): {n} files')
                                             for d, n in compress_old(today, self.log, self.writer.out).items()],
                             daemon=True).start()
        threading.Thread(target=self.stall_guard, daemon=True).start()
        await asyncio.gather(*tasks, self.sample_loop(), self.status_loop())


def main():
    from .procs import recorder_priority
    recorder_priority()          # 22.11: above normal, not the scheduled task's below normal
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
