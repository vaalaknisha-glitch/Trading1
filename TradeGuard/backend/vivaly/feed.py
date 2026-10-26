"""Binance USDT-M public data for the new AI: 1m candles with taker flow, order book, mark price / funding,
open interest, long/short ratios, liquidations. Assembles one bars.COLS row per coin per closed minute."""
import asyncio
import calendar
import io
import re
import json
import time
import zipfile
from collections import defaultdict
import httpx
import numpy as np
import websockets
from .bars import C, COLS, BarStore

REST = 'https://fapi.binance.com'
ARCHIVE = 'https://data.binance.vision/data/futures/um/daily/metrics'
KLINES_ARCHIVE = 'https://data.binance.vision/data/futures/um/daily/klines'
KLINES_MONTHLY = 'https://data.binance.vision/data/futures/um/monthly/klines'
ARCHIVE_LIST = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
CANDLE_COLS = ('open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote')
# Binance shares 2400 weight/min per IP between all bots on the PC; this bot keeps itself well below half of it.
WEIGHT_PER_MIN = 900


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
        self.ws_state = {'public': 'INIT', 'market': 'INIT'}
        self.on_quote = None            # callbacks set by the service
        self.on_minute = None
        self.on_funding = None
        self.offset = 0.0
        self.changed = {r: asyncio.Event() for r in ('public', 'market')}
        self.tasks = []
        self.errors = defaultdict(int)
        self.counts = defaultdict(int)
        self.last_error = {}
        self.ws_url = {}

    def now(self):
        return time.time() + self.offset

    async def get(self, path, weight=1, **params):
        await self.weight.take(weight)
        for attempt in range(3):
            try:
                r = await self.client.get(path, params=params)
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
        return ok

    async def archive_list(self, prefix):
        """Names under a prefix of the public Binance archive (S3 listing, 1000 per page)."""
        out, marker = [], ''
        async with httpx.AsyncClient(timeout=60, trust_env=False) as c:
            for _ in range(50):
                r = await c.get(ARCHIVE_LIST, params=dict(delimiter='/', prefix=prefix, marker=marker))
                r.raise_for_status()
                names = re.findall(r'<(?:Prefix|Key)>' + re.escape(prefix) + r'([^<]+)</(?:Prefix|Key)>', r.text)
                names = [n.rstrip('/') for n in names if n]
                out += names
                if '<IsTruncated>true</IsTruncated>' not in r.text or not names:
                    return out
                nxt = re.search(r'<NextMarker>([^<]+)</NextMarker>', r.text)
                marker = nxt.group(1) if nxt else prefix + names[-1] + ('/' if f'<Prefix>{prefix}{names[-1]}/' in r.text else '')
        return out

    async def archive_symbols(self):
        """Every USDT-M perpetual in the archive, also the ones Binance has delisted (not in exchangeInfo)."""
        names = await self.archive_list('data/futures/um/monthly/klines/')
        return [n for n in names if n.endswith('USDT') and '_' not in n]

    async def archive_daily(self, symbol, first_day):
        """1d klines (rows like the REST ones) from the monthly archive, months from first_day on."""
        files = await self.archive_list(f'data/futures/um/monthly/klines/{symbol}/1d/')
        first = time.strftime('%Y-%m', time.gmtime(first_day * 86400))
        rows = []
        async with httpx.AsyncClient(timeout=60, trust_env=False) as c:
            for f in sorted(files):
                if not f.endswith('.zip') or f[-11:-4] < first:
                    continue
                r = await c.get(f'{KLINES_MONTHLY}/{symbol}/1d/{f}')
                if r.status_code != 200:
                    continue
                z = zipfile.ZipFile(io.BytesIO(r.content))
                for line in z.read(z.namelist()[0]).decode().splitlines():
                    p = line.split(',')
                    try:
                        ts = int(p[0])
                        rows.append([ts if ts < 10**14 else ts // 1000] + [float(v) for v in p[1:11]])
                    except (ValueError, IndexError):
                        continue
        return sorted(rows)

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
            rows = await self.get('/fapi/v1/klines', weight=10, symbol=symbol, interval='1m',
                                  startTime=cursor * 1000, endTime=end * 1000 - 1, limit=1500)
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
        return await self.klines_zip(symbol, f'{KLINES_MONTHLY}/{symbol}/1m/{symbol}-1m-{year:04d}-{month:02d}.zip')

    async def klines_zip(self, symbol, url):
        async with httpx.AsyncClient(timeout=120, trust_env=False) as c:
            r = await c.get(url)
        if r.status_code != 200:
            return False
        z = zipfile.ZipFile(io.BytesIO(r.content))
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

    async def backfill_metrics(self, symbol, day):
        """Open interest and long/short ratios for one UTC day from the public Binance archive (5-minute rows)."""
        name = time.strftime('%Y-%m-%d', time.gmtime(day * 86400))
        async with httpx.AsyncClient(timeout=30, trust_env=False) as c:
            r = await c.get(f'{ARCHIVE}/{symbol}/{symbol}-metrics-{name}.zip')
        if r.status_code != 200:
            return False
        z = zipfile.ZipFile(io.BytesIO(r.content))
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
        return True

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
        """Every 5 minutes: open interest / ratios and the deep book for each coin, spread over the 5 minutes."""
        while True:
            started = time.monotonic()
            for s in list(self.symbols):
                await self.derivatives(s)
                await self.deep_book(s)
                await asyncio.sleep(max(0.0, 300 / max(1, len(self.symbols)) - 0.5))
            await asyncio.sleep(max(1.0, 300 - (time.monotonic() - started)))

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
    def streams(route, symbols):
        kinds = ('bookTicker', 'depth20@500ms') if route == 'public' else ('kline_1m', 'markPrice@1s', 'forceOrder')
        return [f'{s.lower()}@{k}' for s in sorted(symbols) for k in kinds]

    async def subscribe(self, symbols):
        self.symbols = list(dict.fromkeys(symbols))
        for ev in self.changed.values():
            ev.set()
        if not self.tasks:
            self.tasks = [asyncio.create_task(self.stream(r)) for r in ('public', 'market')]
            self.tasks.append(asyncio.create_task(self.snapshots()))

    async def stream(self, route):
        # Binance split futures streams into /public and /market URLs; if a URL gives no data, try the other form.
        urls = [f'wss://fstream.binance.com/{route}/stream', 'wss://fstream.binance.com/stream']
        failures = 0
        while True:
            url = urls[(failures // 2) % len(urls)]
            got = self.counts[route + '_data']
            try:
                self.ws_state[route] = 'CONNECTING'
                self.ws_url[route] = url
                async with websockets.connect(url, ping_interval=20,
                                              ping_timeout=20, max_queue=4096, max_size=2 ** 22) as ws:
                    self.ws_state[route] = 'LIVE'
                    subscribed = set()
                    ident = 0

                    async def sync():
                        nonlocal subscribed, ident
                        want = set(self.streams(route, self.symbols))
                        for method, items in (('UNSUBSCRIBE', subscribed - want), ('SUBSCRIBE', want - subscribed)):
                            items = sorted(items)
                            for i in range(0, len(items), 100):
                                ident += 1
                                await ws.send(json.dumps(dict(method=method, params=items[i:i + 100], id=ident)))
                                await asyncio.sleep(0.3)  # Binance: at most 10 control messages per second
                        subscribed = want

                    await sync()
                    self.changed[route].clear()
                    while True:
                        if self.changed[route].is_set():
                            self.changed[route].clear()
                            await sync()
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        payload = json.loads(raw)
                        self.counts[route] += 1
                        if 'error' in payload or 'code' in payload:
                            self.last_error[route] = str(payload)[:200]
                        if 'data' in payload:
                            self.counts[route + '_data'] += 1
                            failures = 0
                            try:
                                self.message(payload['data'])
                            except Exception:
                                self.errors['message'] += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ws_state[route] = 'RECONNECTING: ' + type(exc).__name__
                self.errors['ws_' + route] += 1
                if self.counts[route + '_data'] == got:
                    failures += 1
            await asyncio.sleep(5)
