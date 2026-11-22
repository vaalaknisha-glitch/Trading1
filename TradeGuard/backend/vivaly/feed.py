"""Binance USDT-M public data for the new AI: 1m candles with taker flow, order book, mark price / funding,
open interest, long/short ratios, liquidations. Assembles one bars.COLS row per coin per closed minute."""
import asyncio
import calendar
import io
import json
import time
import zipfile
import zlib
from collections import defaultdict, deque
import httpx
import numpy as np
import websockets
from .bars import C, COLS, BarStore
from .config import HOME

REST = 'https://fapi.binance.com'
ARCHIVE = 'https://data.binance.vision/data/futures/um/daily/metrics'
SNAPSHOT_CYCLE_S = 300   # snapshots(): open interest / long-short / deep book of each coin every 5 minutes
KLINES_ARCHIVE = 'https://data.binance.vision/data/futures/um/daily/klines'
KLINES_MONTHLY = 'https://data.binance.vision/data/futures/um/monthly/klines'
CANDLE_COLS = ('open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote')
# Binance shares 2400 weight/min per IP between all bots on the PC; this bot keeps itself well below half of it.
WEIGHT_PER_MIN = 900
# Owner 22.11 19:01 PC: the bot's own budget does not see the other programs on the PC (book recorders, the «Стакан v3»
# service): when Binance says the IP already used more than this in the current minute, the bot waits for the next one,
# so the IP never reaches 2400 and real's key is not refused with -1003.
IP_WEIGHT_SOFT = 1800
# Streams per route are spread over several connections (Binance advises splitting the traffic): until 27.10 one
# connection carried all 200 quote streams and every drop (2-3 a minute that day) left all 100 coins without quotes.
CONNECTIONS = {'public': 4, 'market': 2}
WS_LOG = HOME / 'ws.log'


def book_levels(bids, asks):
    """bids/asks: [(price, qty)] best first. Spread, notional in the best 5/20 levels."""
    b = [(float(p), float(q)) for p, q in bids if float(q) > 0]
    a = [(float(p), float(q)) for p, q in asks if float(q) > 0]
    if not b or not a or b[0][0] >= a[0][0]:
        return None
    mid = (b[0][0] + a[0][0]) / 2
    top = lambda side, n: sum(p * q for p, q in side[:n])
    return dict(spread_bps=(a[0][0] - b[0][0]) / mid * 1e4, bid_top5=top(b, 5), ask_top5=top(a, 5),
                bid_top20=top(b, 20), ask_top20=top(a, 20))


def book_bands(bids, asks):
    """Deep REST book: USDT within 50 / 100 bps (only when the snapshot reaches that far) and the biggest wall."""
    b = [(float(p), float(q)) for p, q in bids if float(q) > 0]
    a = [(float(p), float(q)) for p, q in asks if float(q) > 0]
    if not b or not a:
        return {}
    mid = (b[0][0] + a[0][0]) / 2
    out = {}
    for w in (50, 100):
        lo, hi = mid * (1 - w / 1e4), mid * (1 + w / 1e4)
        out[f'bid_{w}'] = sum(p * q for p, q in b if p >= lo) if b[-1][0] <= lo else np.nan
        out[f'ask_{w}'] = sum(p * q for p, q in a if p <= hi) if a[-1][0] >= hi else np.nan
    lo, hi = mid * 0.99, mid * 1.01
    nb = [(p, p * q) for p, q in b if p >= lo]
    na = [(p, p * q) for p, q in a if p <= hi]
    allv = [v for _, v in nb + na]
    if allv:
        med = float(np.median(allv))
        wb, wa = max(nb, key=lambda r: r[1]), max(na, key=lambda r: r[1])
        out['wall_bid_bps'] = (mid - wb[0]) / mid * 1e4
        out['wall_ask_bps'] = (wa[0] - mid) / mid * 1e4
        out['wall_ratio'] = max(wb[1], wa[1]) / med if med > 0 else np.nan
    return out


class Weight:
    """Simple per-minute REST budget."""

    def __init__(self, per_min):
        self.per_min, self.used, self.window = per_min, 0, time.monotonic()

    async def take(self, w):
        while True:
            now = time.monotonic()
            if now - self.window >= 60:
                self.window, self.used = now, 0
            if self.used + w <= self.per_min:
                self.used += w
                return
            await asyncio.sleep(60 - (now - self.window) + 0.1)


class Feed:
    def __init__(self, store: BarStore | None = None):
        self.store = store or BarStore()
        self.client = httpx.AsyncClient(base_url=REST, timeout=20, trust_env=False)
        self.weight = Weight(WEIGHT_PER_MIN)
        self.symbols: list[str] = []
        self.quotes: dict = {}          # symbol -> dict(bid, ask, t)
        self.book: dict = {}            # latest depth20 levels
        self.bands: dict = {}           # latest deep-book bands (REST)
        self.mark: dict = {}            # markPrice stream
        self.settled: dict = {}         # last settled funding (minute, rate) per coin, written into that minute's row
        self.deriv: dict = {}           # oi value, ratios (REST every 5 min)
        self.liq = defaultdict(lambda: [0.0, 0.0])   # current minute liquidations (long, short USDT)
        self.floors: dict[str, float] = {}         # owner 3.11 «Шпильки»: Binance PERCENT_PRICE multiplierDown per coin
        self.ws_state = {f'{r}{i}': 'INIT' for r, n in CONNECTIONS.items() for i in range(n)}
        self.on_quote = None            # callbacks set by the service
        self.on_minute = None
        self.on_funding = None
        self.offset = 0.0
        self.changed = {name: asyncio.Event() for name in self.ws_state}
        self.tasks = []
        self.errors = defaultdict(int)
        self.counts = defaultdict(int)
        self.last_error = {}
        self.ws_url = {}
        self.down_since = {}            # connection -> time it lost the data (drop or start)
        self.drops = deque(maxlen=500)  # recent drops: dict(t, conn, error, ...) (also in data/vivaly/ws.log)
        self.lags = deque(maxlen=7200)  # (time, event-loop delay s) every 0.5 s: one hour

    def now(self):
        return time.time() + self.offset

    async def get(self, path, weight=1, **params):
        await self.weight.take(weight)
        for attempt in range(3):
            hold = getattr(self, 'ip_hold_until', 0.0) - time.time()
            if hold > 0:
                await asyncio.sleep(hold)
            try:
                r = await self.client.get(path, params=params)
                self.note_ip_weight(getattr(r, 'headers', None) or {})
                if r.status_code in (418, 429):
                    await asyncio.sleep(min(120, float(r.headers.get('Retry-After', 30))))
                    continue
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError):
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)
        raise RuntimeError('rate limited')

    def note_ip_weight(self, headers):
        """Binance's weight of the whole IP this minute (all programs on the PC): above IP_WEIGHT_SOFT -> next minute."""
        try:
            used = int(headers.get('x-mbx-used-weight-1m') or 0)
        except (TypeError, ValueError, AttributeError):
            return
        if used > IP_WEIGHT_SOFT:
            now = time.time()
            self.ip_hold_until = now - now % 60 + 61

    async def clock(self):
        t0 = time.time()
        data = await self.get('/fapi/v1/time')
        self.offset = data['serverTime'] / 1000 - (t0 + time.time()) / 2

    # ------------------------------------------------------------------ universe
    async def candidates(self):
        """USDT perpetual coins trading now -> listing day number (stocks, indexes, commodities, pre-market left out).
        The volatility list (universe.py) is chosen from these."""
        info = await self.get('/fapi/v1/exchangeInfo', weight=1)
        ok = {}
        for r in info['symbols']:
            if r.get('status') != 'TRADING' or r.get('contractType') != 'PERPETUAL' or r.get('quoteAsset') != 'USDT':
                continue
            if r.get('underlyingType') not in (None, 'COIN'):
                continue
            ok[r['symbol']] = int(r.get('onboardDate', 0) // 86400000)
            # owner 3.11 «Шпильки»: how far below the mark price Binance accepts a limit BUY (PERCENT_PRICE)
            for f in r.get('filters') or []:
                if f.get('filterType') == 'PERCENT_PRICE':
                    try:
                        self.floors[r['symbol']] = float(f['multiplierDown'])
                    except (KeyError, TypeError, ValueError):
                        pass
        return ok

    async def daily_klines(self, symbol, days):
        return await self.get('/fapi/v1/klines', weight=2 if days < 500 else 5, symbol=symbol, interval='1d',
                              limit=min(days, 1000))

    async def daily_turnover(self, symbol, days=30):
        rows = await self.get('/fapi/v1/klines', weight=1, symbol=symbol, interval='1d', limit=days)
        return np.array([[r[0] / 86400000, float(r[7])] for r in rows])

    # ------------------------------------------------------------------ history
    async def backfill(self, symbol, start, end):
        """Closed 1m candles [start, end) from REST into the bar store."""
        cursor = start // 60 * 60
        while cursor < end:
            # Binance weight by limit: <100 rows 1, <500 2, <=1000 5, more 10; a restart's hole of a few minutes costs
            # 1 instead of 10 (until 27.10 always limit 1500: the REST budget held the history load back)
            limit = int(min(1500, max(1, (end - cursor + 59) // 60)))
            weight = 1 if limit < 100 else 2 if limit < 500 else 5 if limit <= 1000 else 10
            rows = await self.get('/fapi/v1/klines', weight=weight, symbol=symbol, interval='1m',
                                  startTime=cursor * 1000, endTime=end * 1000 - 1, limit=limit)
            rows = [r for r in rows if r[6] < (self.now() - 2) * 1000]
            if not rows:
                break
            t = np.array([r[0] // 1000 for r in rows], dtype=np.int64)
            vals = np.array([[float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7]), float(r[8]),
                              float(r[9]), float(r[10])] for r in rows])
            self.store.write(symbol, t, vals, CANDLE_COLS)
            if t[-1] + 60 <= cursor:
                break
            cursor = int(t[-1]) + 60
        return cursor

    async def backfill_klines_archive(self, symbol, day):
        """1m candles of one past UTC day from the public Binance archive (no REST weight). False if not published."""
        name = time.strftime('%Y-%m-%d', time.gmtime(day * 86400))
        return await self.klines_zip(symbol, f'{KLINES_ARCHIVE}/{symbol}/1m/{symbol}-1m-{name}.zip')

    async def backfill_klines_month(self, symbol, year, month):
        """1m candles of one finished month (one file instead of ~30 daily ones), for the long training history."""
        return await self.klines_zip(symbol, f'{KLINES_MONTHLY}/{symbol}/1m/{symbol}-1m-{year:04d}-{month:02d}.zip',
                                     strict=True)

    async def archive_get(self, url, strict=False):
        """GET from the public archive with one kept-alive client (until 26.10 every file opened its own connection:
        a new TLS handshake for each of the ~30 daily metrics files of a 30-day step). 404 = file not published (the
        coin was not listed yet): None. Other answers (5xx, 403, 429) mean nothing about the coin: with strict they
        raise, so the coin is retried instead of being marked as having no older history."""
        c = getattr(self, 'archive_client', None)
        if c is None:
            c = self.archive_client = httpx.AsyncClient(timeout=120, trust_env=False,
                                                        limits=httpx.Limits(max_connections=64))
        r = await c.get(url)
        if r.status_code == 200:
            return r.content
        if strict and r.status_code != 404:
            raise httpx.HTTPStatusError(f'archive answered {r.status_code}', request=r.request, response=r)
        return None

    async def klines_zip(self, symbol, url, strict=False):
        content = await self.archive_get(url, strict)
        if content is None:
            return False
        # unzip, parse and write in a worker thread: a month is ~43 000 rows and 30 day files, the event loop (live
        # quotes, exits) does not wait for it
        return await asyncio.to_thread(self.write_klines, symbol, content)

    def write_klines(self, symbol, content):
        z = zipfile.ZipFile(io.BytesIO(content))
        t, vals = [], []
        for line in z.read(z.namelist()[0]).decode().splitlines():
            p = line.split(',')
            try:
                ts = int(p[0])
                row = [float(p[i]) for i in (1, 2, 3, 4, 5, 7, 8, 9, 10)]
            except (ValueError, IndexError):
                continue   # header line or a broken row
            t.append((ts // 1000 if ts < 10**14 else ts // 10**6) // 60 * 60)
            vals.append(row)
        if t:
            self.store.write(symbol, np.array(t), np.array(vals), CANDLE_COLS)
        return bool(t)

    async def backfill_funding(self, symbol, start, end=None):
        """Settled funding rates in [start, end) from REST, written at their settlement minutes. Other funding values in
        the covered span are removed: until 26.10 the live feed stored the predicted rate every minute, and next to such
        a run a settlement is not recognisable (labels.settlements), so a coin had no funding feature or label there."""
        first, stop, seen, done = start, (end if end else int(self.now())), [], False
        for _ in range(10):   # 1000 rows per page; coins with 1 h funding need several pages for half a year
            extra = dict(endTime=end * 1000) if end else {}
            rows = await self.get('/fapi/v1/fundingRate', weight=1, symbol=symbol, startTime=start * 1000, limit=1000, **extra)
            if not rows:
                done = True
                break
            t = np.array([int(r['fundingTime']) // 60000 * 60 for r in rows])
            self.store.write(symbol, t, np.array([[float(r['fundingRate'])] for r in rows]), ('funding_rate',))
            seen.extend(int(v) for v in t)
            if len(rows) < 1000:
                done = True
                break
            start = int(t[-1]) + 60
        if seen:
            # the last 10 minutes stay: the live feed writes a settlement there before REST may show it
            upto = min(stop, int(self.now()) - 600) if done else seen[-1] + 60
            self.store.blank(symbol, 'funding_rate', first, upto, seen)

    async def backfill_metrics(self, symbol, day, strict=False):
        """Open interest and long/short ratios for one UTC day from the public Binance archive (5-minute rows)."""
        name = time.strftime('%Y-%m-%d', time.gmtime(day * 86400))
        content = await self.archive_get(f'{ARCHIVE}/{symbol}/{symbol}-metrics-{name}.zip', strict)
        if content is None:
            return False
        await asyncio.to_thread(self.write_metrics, symbol, content)
        return True

    def write_metrics(self, symbol, content):
        z = zipfile.ZipFile(io.BytesIO(content))
        lines = z.read(z.namelist()[0]).decode().splitlines()[1:]
        t, vals = [], []
        for line in lines:
            p = line.split(',')
            try:
                ts = calendar.timegm(time.strptime(p[0], '%Y-%m-%d %H:%M:%S'))
                row = [float(p[3]), float(p[5]), float(p[6])]  # parse first: a row with an empty field is skipped whole
            except (ValueError, IndexError):
                continue
            t.append(ts // 60 * 60)
            vals.append(row)
        if t:
            self.store.write(symbol, np.array(t), np.array(vals), ('oi_value', 'top_pos_ratio', 'global_acc_ratio'))

    # ------------------------------------------------------------------ REST snapshots while running
    async def derivatives(self, symbol):
        m = self.mark.get(symbol, {})
        out = {}
        try:
            oi = await self.get('/fapi/v1/openInterest', weight=1, symbol=symbol)
            if m.get('p'):
                out['oi_value'] = float(oi['openInterest']) * m['p']
            top = await self.get('/futures/data/topLongShortPositionRatio', weight=0, symbol=symbol, period='5m', limit=1)
            if top:
                out['top_pos_ratio'] = float(top[-1]['longShortRatio'])
            glob = await self.get('/futures/data/globalLongShortAccountRatio', weight=0, symbol=symbol, period='5m', limit=1)
            if glob:
                out['global_acc_ratio'] = float(glob[-1]['longShortRatio'])
        except Exception:
            self.errors['derivatives'] += 1
        out['observed'] = self.now()
        self.deriv[symbol] = out

    async def deep_book(self, symbol):
        try:
            data = await self.get('/fapi/v1/depth', weight=10, symbol=symbol, limit=500)
            self.bands[symbol] = dict(book_bands(data['bids'], data['asks']), observed=self.now())
        except Exception:
            self.errors['depth'] += 1

    async def snapshots(self):
        """Every 5 minutes: open interest / ratios and the deep book for each coin, spread over the 5 minutes.
        Owner 29.10 (audit П2): each coin has a fixed slot in the cycle (cycle start + its place x 300 s / coins), so
        its snapshot comes exactly every 300 s like the archive rows. Until 29.10 a fixed pause came after the requests,
        and with ~1 s of requests per coin a cycle of 100 coins took ~6 minutes."""
        started = time.monotonic()
        while True:
            coins = list(self.symbols)
            step = SNAPSHOT_CYCLE_S / max(1, len(coins))
            for i, s in enumerate(coins):
                await asyncio.sleep(max(0.0, started + i * step - time.monotonic()))
                await self.derivatives(s)
                await self.deep_book(s)
            started += SNAPSHOT_CYCLE_S
            # a cycle that ran over (slow exchange) starts the next one now instead of rushing to catch up
            started = max(started, time.monotonic())
            await asyncio.sleep(max(0.0, started - time.monotonic()))

    # ------------------------------------------------------------------ streams
    def minute_row(self, symbol, k):
        """Row for a closed kline k (stream payload)."""
        row = {c: np.nan for c in COLS}
        row.update(open=float(k['o']), high=float(k['h']), low=float(k['l']), close=float(k['c']), volume=float(k['v']),
                   quote_volume=float(k['q']), trades=float(k['n']), taker_buy_base=float(k['V']),
                   taker_buy_quote=float(k['Q']))
        b = self.book.get(symbol)
        if b and self.now() - b['observed'] < 5:
            row.update({k2: v for k2, v in b.items() if k2 != 'observed'})
        d = self.bands.get(symbol)
        if d and self.now() - d['observed'] < 360:
            row.update({k2: v for k2, v in d.items() if k2 != 'observed'})
        m = self.mark.get(symbol)
        if m and self.now() - m['t'] < 10:
            row['premium'] = m['p'] / m['i'] - 1 if m['i'] else np.nan
        dv = self.deriv.get(symbol)
        if dv and self.now() - dv['observed'] < 600:
            row.update({k2: v for k2, v in dv.items() if k2 != 'observed'})
        # funding only at the settlement minute, with the paid rate (as in the history from /fapi/v1/fundingRate);
        # before 26.10 the predicted rate was stored every minute
        st = self.settled.get(symbol)
        if st and st[0] == int(k['t']) // 1000:
            row['funding_rate'] = st[1]
        long_liq, short_liq = self.liq.pop(symbol, [0.0, 0.0])
        row['liq_long_usdt'], row['liq_short_usdt'] = long_liq, short_liq
        return int(k['t']) // 1000, np.array([row[c] for c in COLS])

    def message(self, data):
        e = data.get('e')
        s = data.get('s')
        now = self.now()
        if e == 'bookTicker':
            bid, ask = float(data['b']), float(data['a'])
            if 0 < bid <= ask:
                self.quotes[s] = dict(bid=bid, ask=ask, t=now)
                if self.on_quote:
                    self.on_quote(s, bid, ask, now)
        elif e == 'depthUpdate':
            lv = book_levels(data.get('b', []), data.get('a', []))
            if lv:
                self.book[s] = dict(lv, observed=now)
        elif e == 'markPriceUpdate':
            old = self.mark.get(s)
            m = dict(p=float(data['p']), i=float(data['i']), r=float(data['r']), T=int(data['T']) // 1000, t=now)
            # funding is settled at T: the rate known right before it is the one paid
            if old and old['T'] < m['T'] and old['T'] <= now:
                self.settled[s] = (old['T'] // 60 * 60, old['r'])
                if self.on_funding:
                    self.on_funding(s, old['r'], old['p'], old['T'])
            self.mark[s] = m
        elif e == 'forceOrder':
            o = data['o']
            # a SELL forced order closes a liquidated LONG
            self.liq[o['s']][0 if o['S'] == 'SELL' else 1] += float(o['ap']) * float(o['z'])
        elif e == 'kline':
            k = data['k']
            if k.get('x') and self.on_minute:
                t, row = self.minute_row(s, k)
                self.on_minute(s, t, row)

    @staticmethod
    def streams(route, symbols, part=0):
        """Streams of one connection: a coin always goes to the same connection of its route (stable when the coin list
        changes, so a daily list update moves no other coin)."""
        kinds = ('bookTicker', 'depth20@500ms') if route == 'public' else ('kline_1m', 'markPrice@1s', 'forceOrder')
        n = CONNECTIONS[route]
        mine = [s for s in sorted(symbols) if zlib.crc32(s.encode()) % n == part]
        return [f'{s.lower()}@{k}' for s in mine for k in kinds]

    async def subscribe(self, symbols):
        self.symbols = list(dict.fromkeys(symbols))
        for ev in self.changed.values():
            ev.set()
        if not self.tasks:
            self.tasks = [asyncio.create_task(self.stream(r, i)) for r, n in CONNECTIONS.items() for i in range(n)]
            self.tasks.append(asyncio.create_task(self.snapshots()))
            self.tasks.append(asyncio.create_task(self.lag_watch()))

    # ------------------------------------------------------------------ connection health (27.10)
    async def lag_watch(self):
        """How late the event loop wakes up: a busy loop reads the sockets late, the exchange then sees a slow reader."""
        while True:
            t = time.monotonic()
            await asyncio.sleep(0.5)
            lag = time.monotonic() - t - 0.5
            self.lags.append((time.time(), lag))
            if lag >= 2:
                self.log(dict(kind='LOOP_LAG', lag_s=round(lag, 2)))

    def lag_max(self, seconds):
        since = time.time() - seconds
        return round(max((v for t, v in self.lags if t >= since), default=0.0), 2)

    def log(self, row):
        """One JSON line per drop / long loop delay in data/vivaly/ws.log (time also in PC time), 2 MB then .1."""
        row = dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), pc=time.strftime('%H:%M:%S'), **row)
        try:
            if WS_LOG.exists() and WS_LOG.stat().st_size > 2_000_000:
                WS_LOG.replace(WS_LOG.with_suffix('.log.1'))
            with WS_LOG.open('a', encoding='utf8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        except OSError:
            pass

    @staticmethod
    def close_info(exc):
        """Who closed the connection and why: the exchange's close frame (rcvd) or ours (sent, e.g. 1011 keepalive ping
        timeout = no answer to our ping within ping_timeout)."""
        out = {}
        for side in ('rcvd', 'sent'):
            frame = getattr(exc, side, None)
            if frame is not None:
                out[side] = f'{frame.code} {frame.reason}'.strip()
        return out

    def health(self, symbols):
        """For the status / page: share of coins with a fresh quote, what is down and for how long, drops in the last
        hour, loop delays. The page warns only when quotes are really missing, not on every short reconnect."""
        now, wall = self.now(), time.time()
        fresh = sum(1 for s in symbols if (q := self.quotes.get(s)) and now - q['t'] <= 10)
        down = {c: round(wall - t) for c, t in self.down_since.items()}
        return dict(coins=len(symbols), quotes_fresh=fresh, down=down, down_s=max(down.values(), default=0),
                    drops_1h=sum(1 for d in self.drops if d['t'] >= wall - 3600),
                    drops_1h_by_conn={c: sum(1 for d in self.drops if d['t'] >= wall - 3600 and d['conn'] == c)
                                      for c in self.ws_state},
                    loop_lag_1m=self.lag_max(60), loop_lag_1h=self.lag_max(3600),
                    last_drops=[dict(d, t=time.strftime('%H:%M:%S', time.localtime(d['t']))) for d in list(self.drops)[-5:]])

    # ------------------------------------------------------------------ REST fallback for the live data (27.10)
    async def last_minutes(self, symbol, start, end):
        """Closed 1m candles [start, end) from REST as stream rows (candle columns only), for minutes a stream drop
        lost. At most 99 minutes per call (REST weight 1)."""
        rows = await self.get('/fapi/v1/klines', weight=1, symbol=symbol, interval='1m', startTime=start * 1000,
                              endTime=end * 1000 - 1, limit=99)
        out = []
        for r in rows:
            if r[6] >= (self.now() - 1) * 1000:
                continue          # still open
            row = np.full(len(COLS), np.nan)
            for c, v in zip(CANDLE_COLS, (r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[9], r[10])):
                row[C[c]] = float(v)
            out.append((int(r[0]) // 1000, row))
        return out

    async def rest_quotes(self, symbols):
        """Best bid / ask of every coin from REST (weight 5) for coins whose stream quote is older than 10 s.
        Returns how many were refreshed."""
        data = await self.get('/fapi/v1/ticker/bookTicker', weight=5)
        now, want, got = self.now(), set(symbols), 0
        for r in data:
            s = r.get('symbol')
            q = self.quotes.get(s)
            if s not in want or (q and now - q['t'] <= 10):
                continue
            bid, ask = float(r['bidPrice']), float(r['askPrice'])
            if 0 < bid <= ask:
                self.quotes[s] = dict(bid=bid, ask=ask, t=now)
                got += 1
                if self.on_quote:
                    self.on_quote(s, bid, ask, now)
        return got

    async def stream(self, route, part):
        # Binance split futures streams into /public and /market URLs; if a URL gives no data, try the other form.
        name = f'{route}{part}'
        urls = [f'wss://fstream.binance.com/{route}/stream', 'wss://fstream.binance.com/stream']
        failures = 0
        self.down_since[name] = time.time()
        while True:
            if not self.streams(route, self.symbols, part):
                self.ws_state[name] = 'IDLE'        # no coin falls into this connection now
                self.down_since.pop(name, None)
                await self.changed[name].wait()
                self.changed[name].clear()
                continue
            url = urls[(failures // 2) % len(urls)]
            got = self.counts[name + '_data']
            opened = last_data = time.time()
            try:
                self.ws_state[name] = 'CONNECTING'
                self.ws_url[name] = url
                async with websockets.connect(url, ping_interval=20,
                                              ping_timeout=20, max_queue=4096, max_size=2 ** 22) as ws:
                    self.ws_state[name] = 'LIVE'
                    opened = last_data = time.time()
                    subscribed = set()
                    ident = 0

                    async def sync():
                        nonlocal subscribed, ident
                        want = set(self.streams(route, self.symbols, part))
                        for method, items in (('UNSUBSCRIBE', subscribed - want), ('SUBSCRIBE', want - subscribed)):
                            items = sorted(items)
                            for i in range(0, len(items), 100):
                                ident += 1
                                await ws.send(json.dumps(dict(method=method, params=items[i:i + 100], id=ident)))
                                await asyncio.sleep(0.3)  # Binance: at most 10 control messages per second
                        subscribed = want

                    await sync()
                    self.changed[name].clear()
                    while True:
                        if self.changed[name].is_set():
                            self.changed[name].clear()
                            await sync()
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        payload = json.loads(raw)
                        self.counts[route] += 1
                        if 'error' in payload or 'code' in payload:
                            self.last_error[name] = str(payload)[:200]
                        if 'data' in payload:
                            self.counts[route + '_data'] += 1
                            self.counts[name + '_data'] += 1
                            last_data = time.time()
                            self.down_since.pop(name, None)
                            failures = 0
                            try:
                                self.message(payload['data'])
                            except Exception:
                                self.errors['message'] += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                now = time.time()
                self.ws_state[name] = 'RECONNECTING: ' + type(exc).__name__
                self.errors['ws_' + route] += 1
                self.down_since.setdefault(name, now)
                if self.counts[name + '_data'] == got:
                    failures += 1
                drop = dict(t=now, conn=name, error=f'{type(exc).__name__}: {str(exc)[:160]}', **self.close_info(exc),
                            connected_s=round(now - opened, 1), silent_s=round(now - last_data, 1),
                            loop_lag_1m=self.lag_max(60), streams=len(self.streams(route, self.symbols, part)))
                self.drops.append(drop)
                self.log(dict(kind='DROP', **{k: v for k, v in drop.items() if k != 't'}))
            # quick first retry after a working connection, slower while the exchange keeps refusing
            await asyncio.sleep(1 if failures == 0 else 5)
