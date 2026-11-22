"""Liquidations of ALL Binance futures coins and top-trader / global long-short ratios of all USDT-M coins every 5 min
(owner 6.11.2026 22:40 PC: «закинь в отдельный тред, пускай доделает, чтобы тоже записывала»).

Why: the levels research (thread «Проверить зацепку стакана на тиках») found that the change of the top traders'
long/short position ratio over the hour before a touch filters «Уровни v5т» entries (rule toplsr_ch of PR #309).
Binance keeps these ratios only 30 days, and the bot's own bars hold them (and liquidations) only for its ~100 coins.
Binance's public archive has no USDT-M liquidations at all. This process keeps both for every coin, for research.
The trading bot does not read these files; entry / exit logic is not touched.

1) Liquidations: one websocket `!forceOrder@arr` (every forced order of every futures coin; Binance sends at most one
   per coin per second, the largest of that second). Every event is one line, appended within a second:
   `<recordings dir>/liquidations/liquidations-<UTC day>.csv`
       time,event_time,symbol,side,order_type,tif,qty,price,avg_price,status,last_qty,filled_qty,usdt
   `time` = order time T (ms), `side` SELL = a liquidated LONG, BUY = a liquidated SHORT, `usdt` = avg_price × filled_qty.
   Yesterday's file is gzipped at day change.
2) Long/short ratios (period 5m) of every USDT-M perpetual coin that is trading (exchangeInfo, ~500 coins), three kinds:
   top_position = /futures/data/topLongShortPositionRatio, top_account = .../topLongShortAccountRatio,
   global_account = .../globalLongShortAccountRatio.
   `<recordings dir>/long_short/<kind>/<COIN>/<COIN>-<kind>-<YYYY-MM>.csv`:  timestamp,long_short_ratio,long,short
   (`timestamp` = Binance's, ms; `long`/`short` = shares 0…1). A series is read from where its file ends with
   startTime/endTime windows of 500 rows, so the first start fills the last 29 days (Binance's limit) and a pause or a
   restart leaves no gap. Weight: these endpoints have weight 0 but a limit of 1 000 requests per 5 min per IP, which the
   bot shares (~200 per 5 min for its ~100 coins). This process sends at most REQ_PER_5MIN (one every 0.75 s), none
   while Binance reports more than WEIGHT_SOFT weight used this minute (for exchangeInfo), pauses on 429/418 for
   Retry-After. Fill of 29 days for ~1 600 series takes ~6 h; after that every series is fresh within ~20 min, the
   bot's coins ~3× more often.

Without recordings.json the files go to `data/vivaly/`. Lock, status.json and recorder.log stay in
`data/vivaly/liq_lsr/` on C (the watchdog, scripts/restart_helper.py, keeps the process alive as «liq»). Stops writing
below DISK_MIN_GB free or when the recordings folder is missing; ends itself after STALL_EXIT_S without a write.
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
from .config import HOME
from .book_recorder import Lock, WS_URLS, day_of, data_root, storage_problem, free_gb, universe

OUT = HOME / 'liq_lsr'          # lock, status.json, recorder.log (always on C)
LIQ_NAME, LSR_NAME = 'liquidations', 'long_short'
LIQ_HEADER = 'time,event_time,symbol,side,order_type,tif,qty,price,avg_price,status,last_qty,filled_qty,usdt\n'
LSR_HEADER = 'timestamp,long_short_ratio,long,short\n'
KINDS = {
    'top_position': '/futures/data/topLongShortPositionRatio',
    'top_account': '/futures/data/topLongShortAccountRatio',
    'global_account': '/futures/data/globalLongShortAccountRatio',
}
API = 'https://fapi.binance.com'
PERIOD_MS = 300_000
ROWS = 500                       # Binance's max per request
HISTORY_DAYS = 29                # Binance keeps 30 days; a startTime older than that is refused
DUE_S = 360                      # a 5-minute row is published a little after its period: ask again 6 min after the last
EMPTY_RETRY_S = 300
REQ_PER_5MIN = 400               # of the 1 000 per IP; the bot uses ~200
WEIGHT_SOFT = 1300
BOT_PRIORITY = 3.0               # the bot's coins are asked ~3× more often
SYMBOLS_EVERY_S = 3600
STATUS_EVERY_S = 10
DISK_MIN_GB = 20
STALL_EXIT_S = 600
LIQ_URL = 1                      # WS_URLS[1] = /market/stream: 6.11 the cloud got forceOrder only there (/stream silent)


def data_dirs(root=...):
    """(liquidations dir, long_short dir) under the recordings folder, (None, None) when recordings.json is broken."""
    root = data_root() if root is ... else root
    if root is None:
        return None, None
    return root / LIQ_NAME, root / LSR_NAME


def liq_file(day, out):
    return out / f'liquidations-{day}.csv'


def lsr_file(kind, symbol, t_ms, out):
    month = time.strftime('%Y-%m', time.gmtime(t_ms / 1000))
    return out / kind / symbol / f'{symbol}-{kind}-{month}.csv'


def liq_line(data):
    """One CSV line of a forceOrder event, or None for anything else."""
    if not isinstance(data, dict) or data.get('e') != 'forceOrder':
        return None
    o = data.get('o') or {}
    try:
        ap, z = float(o['ap']), float(o['z'])
        return (f"{int(o['T'])},{int(data.get('E') or 0)},{o['s']},{o['S']},{o.get('o', '')},{o.get('f', '')},"
                f"{o.get('q', '')},{o.get('p', '')},{o['ap']},{o.get('X', '')},{o.get('l', '')},{o['z']},{ap * z:.10g}\n")
    except (KeyError, TypeError, ValueError):
        return None


def lsr_lines(rows, after_ms):
    """CSV lines of Binance ratio rows newer than `after_ms`, oldest first; and the newest timestamp (or None)."""
    out, last = [], None
    good = []
    for r in rows or []:
        try:
            good.append((int(r['timestamp']), float(r['longShortRatio']), r.get('longAccount', ''), r.get('shortAccount', '')))
        except (KeyError, TypeError, ValueError):
            continue
    for ts, ratio, lo, sh in sorted(good):
        if ts <= after_ms or (last is not None and ts <= last):
            continue
        out.append(f'{ts},{ratio:.10g},{lo},{sh}\n')
        last = ts
    return out, last


def last_ts(kind, symbol, out):
    """The newest timestamp (ms) already written for a series, or None. Reads only the tail of its newest file."""
    d = out / kind / symbol
    try:
        files = sorted(d.glob(f'{symbol}-{kind}-*.csv'))
    except OSError:
        return None
    for f in reversed(files):
        try:
            with f.open('rb') as fh:
                size = fh.seek(0, 2)
                fh.seek(max(0, size - 4096))
                lines = fh.read().decode('utf8', 'replace').splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            try:
                return int(line.split(',', 1)[0])
            except ValueError:
                continue
    return None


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
        log(f'{path.name}: cut {size - keep} bytes of a half-written line')
    return size - keep


def append(path, lines, header, checked=None, log=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if checked is not None and path not in checked:
        whole_lines(path, log)
        checked.add(path)
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf8', newline='\n') as f:
        f.write((header if new else '') + ''.join(lines))


def compress_day(day, out, log=None):
    """Gzips the liquidations file of `day`; the .csv goes only after its .gz is complete."""
    f = liq_file(day, out)
    if not f.exists():
        return 0
    gz, k = f.with_name(f.name + '.gz'), 2
    while gz.exists():
        gz, k = f.with_name(f'{f.stem}.{k}.csv.gz'), k + 1
    try:
        with f.open('rb') as src, gzip.open(gz.with_suffix('.tmp'), 'wb', compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        gz.with_suffix('.tmp').replace(gz)
        f.unlink()
        return 1
    except OSError as exc:
        if log:
            log(f'compress {f.name}: {exc}')
        return 0


def read_liq(path):
    """One liquidations day file (plain or .gz) as a list of dicts (research helper)."""
    path = Path(path)
    raw = gzip.open(path, 'rt', encoding='utf8').read() if path.suffix == '.gz' else path.read_text(encoding='utf8')
    lines = raw.splitlines()
    if not lines:
        return []
    head = lines[0].split(',')
    return [dict(zip(head, ln.split(','))) for ln in lines[1:] if ln.count(',') == len(head) - 1]


def read_lsr(kind, symbol, out=None):
    """All rows of one series as [(timestamp_ms, ratio, long, short)], oldest first (research helper)."""
    out = out or data_dirs()[1] or HOME / LSR_NAME
    rows = []
    for f in sorted((out / kind / symbol).glob(f'{symbol}-{kind}-*.csv')):
        for ln in f.read_text(encoding='utf8').splitlines()[1:]:
            p = ln.split(',')
            try:
                rows.append((int(p[0]), float(p[1]), float(p[2] or 'nan'), float(p[3] or 'nan')))
            except (ValueError, IndexError):
                continue
    return rows


class Rest:
    """Paced REST calls: at most REQ_PER_5MIN per 5 minutes, Binance's own weight count, a hold after 429/418."""
    def __init__(self):
        self.used = 0
        self.used_at = 0.0
        self.hold_until = 0.0
        self.sent = []           # send times of the last 5 minutes
        self.count = 0

    def wait_s(self, now):
        if now < self.hold_until:
            return self.hold_until - now
        if self.used > WEIGHT_SOFT and int(now // 60) == int(self.used_at // 60):
            return 60 - now % 60 + 1
        self.sent = [t for t in self.sent if now - t < 300]
        if len(self.sent) >= REQ_PER_5MIN:
            return 300 - (now - self.sent[0]) + 0.1
        return 0.0

    def get(self, path, **params):
        self.sent.append(time.time())
        url = API + path + ('?' + urllib.parse.urlencode(params) if params else '')
        req = urllib.request.Request(url, headers={'User-Agent': 'vivaly-liq-lsr'})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                try:
                    self.used = int(r.headers.get('X-MBX-USED-WEIGHT-1M') or 0)
                    self.used_at = time.time()
                except (TypeError, ValueError):
                    pass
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


def perpetuals(info):
    """USDT-M perpetual coins that are trading, from /fapi/v1/exchangeInfo."""
    return sorted(s['symbol'] for s in (info or {}).get('symbols', [])
                  if s.get('contractType') == 'PERPETUAL' and s.get('quoteAsset') == 'USDT'
                  and s.get('status') == 'TRADING' and str(s.get('symbol', '')).isascii())


def window(cursor_ms, now_ms):
    """startTime/endTime of the next request of a series whose rows are known up to `cursor_ms` (None: none yet)."""
    oldest = now_ms - HISTORY_DAYS * 86_400_000
    start = oldest if cursor_ms is None else max(cursor_ms + 1, oldest)
    return start, min(now_ms, start + ROWS * PERIOD_MS - 1)


class Recorder:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.logf = OUT / 'recorder.log'
        self.root = data_root()                       # read once: a new place needs a restart (the watchdog does it)
        liq, lsr = data_dirs(self.root)
        self.liq_out = liq or OUT / LIQ_NAME
        self.lsr_out = lsr or OUT / LSR_NAME
        self.rest = Rest()
        self.symbols, self.symbols_at, self.bot = [], 0.0, set()
        self.cursor, self.next_at = {}, {}            # (kind, symbol) -> newest ms written / don't ask before (s)
        self.checked = set()
        self.liq_buf = []
        self.counts = dict(liq_events=0, liq_lines=0, lsr_rows=0, lsr_requests=0, lsr_empty=0, lsr_errors=0)
        self.liq_ws, self.liq_ws_since, self.liq_last = 'CONNECTING', time.time(), None
        self.liq_hour = []
        self.errors = {}
        self.started, self.paused, self.pause_reason = time.time(), None, None
        self.progress_at = time.time()
        self.day = day_of(time.time())

    def log(self, text):
        try:
            with self.logf.open('a', encoding='utf8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')
        except OSError:
            pass

    # -- liquidations
    async def liq_stream(self):
        import websockets
        failures = 0
        while True:
            url = WS_URLS[(LIQ_URL + failures // 2) % len(WS_URLS)] + '?streams=!forceOrder@arr'
            try:
                self.liq_ws = 'CONNECTING'
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192) as ws:
                    self.set_ws('LIVE')
                    self.log(f'liquidations: connected {url}')
                    while True:
                        # all coins together: a quiet minute is possible at night, 10 quiet minutes are not
                        payload = json.loads(await asyncio.wait_for(ws.recv(), timeout=600))
                        line = liq_line(payload.get('data') if 'data' in payload else payload)
                        if line:
                            failures = 0
                            self.counts['liq_events'] += 1
                            self.liq_last = time.time()
                            self.liq_hour.append(self.liq_last)
                            self.liq_buf.append(line)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.errors['liq_ws'] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.set_ws('DOWN')
                self.log(f'liquidations: {self.errors["liq_ws"]}')
                await asyncio.sleep(min(60, 2 ** min(failures, 6)))

    def set_ws(self, state):
        if state != self.liq_ws:
            self.liq_ws, self.liq_ws_since = state, time.time()

    def flush_liq(self, now):
        """Appends the buffered events to today's file (once a second). Returns the lines written."""
        if not self.liq_buf:
            return 0
        lines, self.liq_buf = self.liq_buf, []
        day = day_of(now)
        append(liq_file(day, self.liq_out), lines, LIQ_HEADER, self.checked, self.log)
        self.counts['liq_lines'] += len(lines)
        return len(lines)

    async def liq_loop(self):
        while True:
            await asyncio.sleep(1)
            now = time.time()
            if self.disk_low():
                self.liq_buf = self.liq_buf[-100_000:]    # keep memory bounded while the drive is away
                continue
            try:
                if self.flush_liq(now):
                    self.progress_at = now
            except OSError as exc:
                self.errors['liq_write'] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'liquidations write: {self.errors["liq_write"]}')
                continue
            day = day_of(now)
            if day != self.day:
                old, self.day = self.day, day
                out = self.liq_out
                threading.Thread(target=lambda: self.log(f'compressed {old}: {compress_day(old, out, self.log)}'),
                                 daemon=True).start()

    # -- long/short ratios
    async def refresh_symbols(self, force=False):
        now = time.time()
        if not force and now - self.symbols_at < SYMBOLS_EVERY_S:
            return
        if self.rest.wait_s(now):
            return
        try:
            info = await asyncio.to_thread(self.rest.get, '/fapi/v1/exchangeInfo')
        except Exception as exc:
            self.errors['symbols'] = f'{type(exc).__name__}: {str(exc)[:160]}'
            self.log(f'exchangeInfo: {self.errors["symbols"]}')
            self.symbols_at = now - SYMBOLS_EVERY_S + 120    # try again in 2 min
            return
        self.symbols_at = now
        new = perpetuals(info)
        self.bot = set(universe())
        if new and new != self.symbols:
            self.log(f'coins: {len(new)} (was {len(self.symbols)})')
            self.symbols = new
            for kind in KINDS:
                for s in new:
                    if (kind, s) not in self.cursor:
                        self.cursor[(kind, s)] = await asyncio.to_thread(last_ts, kind, s, self.lsr_out)

    def pick(self, now):
        """The series to ask next: the furthest behind, the bot's coins weighted up; None when none is due."""
        now_ms = now * 1000
        best, score = None, 0.0
        wanted = set(self.symbols)
        for (kind, s), cur in self.cursor.items():
            if s not in wanted or self.next_at.get((kind, s), 0) > now:
                continue
            lag = (now_ms - cur) / 1000 if cur is not None else HISTORY_DAYS * 86400
            if lag < DUE_S:
                continue
            sc = lag * (BOT_PRIORITY if s in self.bot else 1.0)
            if sc > score:
                best, score = (kind, s), sc
        return best

    def on_rows(self, kind, symbol, rows, start, end, now):
        """Writes the new rows of one answer and moves the series' cursor. Returns the rows written."""
        cur = self.cursor.get((kind, symbol))
        lines, last = lsr_lines(rows, cur if cur is not None else start - 1)
        if lines:
            by_file = {}
            for ln in lines:
                ts = int(ln.split(',', 1)[0])
                by_file.setdefault(lsr_file(kind, symbol, ts, self.lsr_out), []).append(ln)
            for path, part in by_file.items():
                append(path, part, LSR_HEADER, self.checked, self.log)
            self.cursor[(kind, symbol)] = last
            self.counts['lsr_rows'] += len(lines)
            return len(lines)
        self.counts['lsr_empty'] += 1
        if end < now * 1000 - DUE_S * 1000:
            self.cursor[(kind, symbol)] = end                  # a window with no rows (before listing): move on
        else:
            self.next_at[(kind, symbol)] = now + EMPTY_RETRY_S
        return 0

    async def lsr_loop(self):
        await self.refresh_symbols(force=True)
        while True:
            await asyncio.sleep(0.05)
            now = time.time()
            wait = self.rest.wait_s(now)
            if wait:
                await asyncio.sleep(min(wait, 30))
                continue
            await self.refresh_symbols()
            if self.disk_low():
                await asyncio.sleep(10)
                continue
            gap = 300 / REQ_PER_5MIN
            sent = self.rest.sent[-1] if self.rest.sent else 0
            if now - sent < gap:
                await asyncio.sleep(gap - (now - sent))
                continue
            key = self.pick(now)
            if key is None:
                await asyncio.sleep(1)
                continue
            kind, sym = key
            start, end = window(self.cursor.get(key), int(now * 1000))
            self.counts['lsr_requests'] += 1
            try:
                rows = await asyncio.to_thread(self.rest.get, KINDS[kind], symbol=sym, period='5m', limit=ROWS,
                                               startTime=start, endTime=end)
            except Exception as exc:
                self.counts['lsr_errors'] += 1
                self.errors['lsr'] = f'{kind} {sym} {type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'long/short: {self.errors["lsr"]}')
                self.next_at[key] = time.time() + 600      # a coin Binance refuses (delisting, no data): later
                continue
            try:
                if self.on_rows(kind, sym, rows if isinstance(rows, list) else [], start, end, time.time()):
                    self.progress_at = time.time()
            except OSError as exc:
                self.errors['lsr_write'] = f'{type(exc).__name__}: {str(exc)[:160]}'
                self.log(f'long/short write: {self.errors["lsr_write"]}')

    # -- guards and status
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

    def stall_guard(self):
        while True:
            time.sleep(30)
            if self.paused:
                self.progress_at = time.time()
                continue
            idle = time.time() - self.progress_at
            if idle > STALL_EXIT_S:
                self.log(f'stalled: nothing written for {idle:.0f} s (liquidations {self.liq_ws}), exiting for a fresh start')
                os._exit(3)

    def status(self, now):
        now_ms = now * 1000
        wanted = set(self.symbols)
        series = [(k, c) for k, c in self.cursor.items() if k[1] in wanted]
        fresh = sum(1 for _, c in series if c is not None and now_ms - c <= 3600_000)
        behind = [now_ms - c if c is not None else HISTORY_DAYS * 86400_000 for _, c in series]
        self.liq_hour = [t for t in self.liq_hour if now - t < 3600]
        return dict(t=now, started=self.started, pid=os.getpid(), last_write=self.progress_at,
                    liq_ws=self.liq_ws, liq_ws_since=self.liq_ws_since, liq_last_event=self.liq_last,
                    liq_events_1h=len(self.liq_hour), lsr_coins=len(self.symbols), lsr_series=len(series),
                    lsr_fresh_1h=fresh, lsr_max_behind_h=round(max(behind) / 3600_000, 1) if behind else None,
                    totals=dict(self.counts), requests=self.rest.count, requests_5min=len(self.rest.sent),
                    used_weight_1m=self.rest.used, errors=dict(self.errors), paused=self.paused,
                    paused_reason=self.pause_reason, day=self.day, liq_dir=str(self.liq_out), lsr_dir=str(self.lsr_out),
                    disk_free_gb=free_gb(self.root))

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
        self.log(f'start: liquidations to {self.liq_out}, long/short to {self.lsr_out}')
        today = self.day
        if not storage_problem(self.root, DISK_MIN_GB):
            out = self.liq_out
            old = sorted({f.name[13:23] for f in out.glob('liquidations-*.csv') if f.name[13:23] < today}) if out.exists() else []
            threading.Thread(target=lambda: [self.log(f'compressed {d} (left from before the start): {compress_day(d, out, self.log)}')
                                             for d in old], daemon=True).start()
        threading.Thread(target=self.stall_guard, daemon=True).start()
        await asyncio.gather(self.liq_stream(), self.liq_loop(), self.lsr_loop(), self.status_loop())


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
