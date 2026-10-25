"""Public-only recording service; independent of all trading services."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shutil
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import websockets

from backend.derivatives.liquidations import normalize_liquidations
from backend.market.rest import BybitRESTClient
from backend.market.normalizer import normalize_instruments
from backend.market.subscriptions import SubscriptionManager
from backend.market.websocket import BybitPublicWebSocket
from .aggregation import RecorderBook, TradeSeconds
from .storage import Store, atomic_json, day_of

log = logging.getLogger('flow_recorder')
ROOT = Path(__file__).resolve().parents[2] / 'data' / 'flow'
TOPICS = ('publicTrade', 'allLiquidation', 'orderbook.50', 'tickers')
TICKER_FIELDS = ('openInterest', 'openInterestValue', 'fundingRate', 'nextFundingTime',
                 'markPrice', 'indexPrice', 'lastPrice', 'bid1Price', 'ask1Price', 'turnover24h')

# stocks, metals, stablecoins and fiat (kept from the removed rotation bot)
EXCLUDED_BASES = frozenset({
    'NVDA', 'SOXL', 'TSLA', 'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'GOOG', 'META', 'NFLX', 'COIN', 'MSTR',
    'HOOD', 'CRCL', 'SPY', 'QQQ', 'TQQQ', 'AMD', 'INTC', 'PLTR', 'BABA', 'XAU', 'XAUT', 'PAXG', 'XAG',
    'USDC', 'USDE', 'FDUSD', 'DAI', 'TUSD', 'USDD', 'PYUSD', 'USD1', 'RLUSD', 'EUR', 'GBP',
})


def now_ms():
    return int(time.time() * 1000)


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def linear_active(instruments):
    return {i.symbol for i in instruments if i.quote_coin == 'USDT' and i.settle_coin == 'USDT'
            and i.status.value == 'Trading' and i.contract_type == 'LinearPerpetual'}


def scanner_symbols(root):
    """Coins the scanner evaluated in the last 24 h (its candle files are rewritten while it watches them)."""
    folder = Path(root).parent / 'multi_market' / 'candles'
    now = time.time()
    return sorted(p.stem for p in folder.glob('*.npy') if now - p.stat().st_mtime < 86400) if folder.exists() else []


def select_universe(instruments, tickers, symbol_types=None):
    symbol_types = symbol_types or {}
    eligible = {i.symbol for i in instruments if i.base_coin.upper() not in EXCLUDED_BASES
                and symbol_types.get(i.symbol, '').lower() not in {'stock', 'commodity', 'etf', 'forex', 'xstocks', 'mstocks'}
                and i.quote_coin == 'USDT' and i.settle_coin == 'USDT'
                and i.status.value == 'Trading' and i.contract_type == 'LinearPerpetual'}
    rows = sorted((r for r in tickers if r['symbol'] in eligible),
                  key=lambda r: (-(finite(r.get('turnover24h')) or 0), r['symbol']))
    symbols = [r['symbol'] for r in rows[:30]]
    for symbol in ('BTCUSDT', 'ETHUSDT'):
        if symbol not in symbols:
            if symbol not in eligible:
                raise RuntimeError(f'{symbol} not an active USDT perpetual')
            symbols.append(symbol)
    return symbols


class RecorderSubscriptions(SubscriptionManager):
    """Reuse acknowledgments, batching, heartbeat and reconnect loop unchanged."""
    def __init__(self, handler, disconnected):
        endpoint = BybitPublicWebSocket().url
        def connect(_url, **kwargs):
            return websockets.connect(endpoint, **kwargs, max_queue=1024, max_size=8 * 1024 * 1024)
        super().__init__(handler, connect=connect, retry_delay=1, on_disconnect=self.disconnected)
        self.callback = disconnected
        self.failures = 0
        self.stable_since = None

    async def handle(self, message):
        if self.stable_since is None:
            self.stable_since = time.monotonic()
        if time.monotonic() - self.stable_since > 60:
            self.failures = 0
        await super().handle(message)

    def disconnected(self):
        self.failures += 1
        self.retry_delay = min(60, 2 ** min(self.failures - 1, 6))
        self.stable_since = None
        self.callback(self)


class Recorder:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.store = Store(root)
        self.trades = TradeSeconds(self.store.watermarks)
        self.started = now_ms()
        self.symbols = []
        self.books = {}
        self.tickers = {}
        self.last = {}
        self.coverage = {}
        self.managers = []
        self.workers = []
        self.messages = 0
        self.last_messages = 0
        self.last_status_at = self.started
        self.gaps = Counter()
        self.gap_day = day_of(self.started)
        self.slow_books = False
        self.state = 'STARTING'
        self.previous = json.loads((self.root / 'status.json').read_text('utf-8')) if (self.root / 'status.json').exists() else {}
        self.previous_flush = self.previous.get('last_flush_ms')
        if self.previous.get('updated_at') and day_of(self.previous['updated_at']) == self.gap_day:
            self.gaps.update(self.previous.get('gaps_today', {}))
        self.day_base_bytes = self.size_today()
        self.day_measurement_start = self.started
        self.last_sample_second = None
        self.observation_started = {}

    def event(self, topic, state, reason, start, end=None):
        symbol = topic.rsplit('.', 1)[-1]
        self.store.add('coverage', dict(event_id=uuid.uuid4().hex, timestamp=start, end_timestamp=end,
            symbol=symbol, topic=topic, state=state, reason=reason, recorded_at=now_ms()))

    def transition(self, topic, state, reason, stamp):
        old = self.coverage.get(topic)
        if old and old[0] == state and old[1] == reason:
            return False
        if old:
            stamp = max(stamp, old[2])
            self.event(topic, old[0], old[1], old[2], stamp)
        self.coverage[topic] = (state, reason, stamp)
        if state in ('GAP', 'UNCERTAIN', 'LATE_DATA'):
            self.gaps[reason] += 1
        return True

    def checkpoint_coverage(self, stamp):
        for topic, (state, reason, start) in list(self.coverage.items()):
            self.event(topic, state, reason, start, stamp)
            self.coverage[topic] = (state, reason, stamp)

    def disconnected(self, manager):
        stamp = now_ms()
        for topic in manager.desired:
            self.transition(topic, 'GAP', 'DISCONNECTED', stamp)
            symbol = topic.rsplit('.', 1)[-1]
            if symbol in self.books:
                self.books[symbol].reset()
            self.tickers.pop(symbol, None)
        log.warning('Disconnected: %s', manager.error or 'reconnect/shutdown')

    async def message(self, msg):
        topic, stamp = msg['topic'], now_ms()
        symbol = topic.rsplit('.', 1)[-1]
        self.messages += 1
        self.last[topic] = stamp
        self.transition(topic, 'OBSERVED', 'MESSAGES_RECEIVED', stamp)
        try:
            if topic.startswith('publicTrade.'):
                self.trades.add(msg)
            elif topic.startswith('allLiquidation.'):
                for r in normalize_liquidations(msg):
                    self.store.add('liquidations', dict(timestamp=int(r.timestamp.timestamp() * 1000),
                        received_at=stamp, symbol=r.symbol, side=r.side, exchange_side=r.exchange_side,
                        price=r.price, volume=r.size, notional=r.notional, event_id=r.event_id,
                        exchange_message_timestamp=msg.get('ts')))
            elif topic.startswith('orderbook.'):
                book = self.books[symbol]
                if not book.apply(msg):
                    self.transition(topic, 'GAP', book.reason or 'BOOK_RESET', stamp)
                    for manager in self.managers:
                        if topic in manager.desired:
                            manager.request_reconnect('Book invalid: fresh subscription/snapshot required')
            elif topic.startswith('tickers.'):
                if msg.get('type') == 'snapshot':
                    self.tickers[symbol] = {}
                if symbol not in self.tickers:
                    self.transition(topic, 'GAP', 'TICKER_DELTA_WITHOUT_SNAPSHOT', stamp)
                    return
                # Missing keys in a delta mean unchanged; explicit null stays missing.
                self.tickers[symbol].update({k: finite(v) for k, v in msg['data'].items() if k in TICKER_FIELDS})
                self.tickers[symbol]['exchange_timestamp'] = msg.get('ts')
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            self.transition(topic, 'GAP', 'INVALID_MESSAGE', stamp)
            log.exception('Invalid %s: %s', topic, exc)
            for manager in self.managers:
                if topic in manager.desired:
                    manager.request_reconnect('Invalid market message')

    async def instruments(self, client):
        raw = []; cursor = None; seen = set()
        while True:
            params = {'category': 'linear', 'settleCoin': 'USDT', 'limit': 1000}
            if cursor: params['cursor'] = cursor
            page = await client.request('/v5/market/instruments-info', params)
            raw.extend(page.get('list', []))
            cursor = page.get('nextPageCursor')
            if not cursor: break
            if cursor in seen: raise RuntimeError('Repeated instruments cursor')
            seen.add(cursor)
        return raw

    async def universe(self, client, *, refresh=False):
        day = day_of(now_ms())
        path = self.root / 'universe' / f'{day}.json'
        saved = json.loads(path.read_text('utf-8')) if path.exists() else {}
        # Scanner coins are recorded too, so its trades can be studied with flow data. Coins are only added during a day.
        wanted = scanner_symbols(self.root)
        if saved.get('schema_version') == 2 and not refresh:
            symbols = saved['symbols']
            missing = [s for s in wanted if s not in symbols and s not in saved.get('scanner_unavailable', [])]
            if missing:
                active = linear_active(normalize_instruments(await self.instruments(client)))
                added = [s for s in missing if s in active]
                symbols = symbols + added
                atomic_json(path, {**saved, 'symbols': symbols,
                                   'scanner_added': saved.get('scanner_added', []) + added,
                                   'scanner_unavailable': saved.get('scanner_unavailable', []) + [s for s in missing if s not in active]})
        else:
            raw = await self.instruments(client)
            instruments = normalize_instruments(raw)
            symbol_types = {r['symbol']: r.get('symbolType', '') for r in raw}
            tickers = await client.request('/v5/market/tickers', {'category': 'linear'})
            symbols = select_universe(instruments, tickers['list'], symbol_types)
            active = linear_active(instruments)
            added = [s for s in wanted if s in active and s not in symbols]
            symbols = symbols + added
            atomic_json(path, dict(schema_version=2, timestamp=now_ms(), symbols=symbols,
                rule='top30_turnover24h_plus_BTC_ETH_plus_scanner_coins', scanner_added=added,
                scanner_unavailable=[s for s in wanted if s not in active],
                symbol_types={s: symbol_types.get(s, '') for s in symbols},
                turnover24h={r['symbol']: r.get('turnover24h') for r in tickers['list'] if r['symbol'] in symbols},
                excluded_bases=sorted(EXCLUDED_BASES)))
        if symbols == self.symbols:
            return
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        stamp = now_ms()
        for topic in list(self.coverage):
            old = self.coverage.pop(topic)
            self.event(topic, old[0], old[1], old[2], stamp)
        self.symbols = symbols
        self.books = {s: RecorderBook(s) for s in symbols}
        self.tickers.clear()
        self.last.clear()
        self.managers = []
        # <=8 symbols/connection, <=32 topics/request, comfortably below 21,000 characters.
        for offset in range(0, len(symbols), 8):
            manager = RecorderSubscriptions(self.message, self.disconnected)
            topics = [f'{t}.{s}' for s in symbols[offset:offset + 8] for t in TOPICS]
            if len(json.dumps(topics)) >= 21000:
                raise ValueError('Bybit subscription length exceeded')
            manager.set_topics(topics)
            for topic in topics:
                self.transition(topic, 'GAP', 'AWAITING_SUBSCRIPTION', stamp)
                self.observation_started[topic] = stamp
                if self.previous_flush:
                    self.event(topic, 'GAP', 'PROCESS_STOP_OR_UNFLUSHED_TAIL', self.previous_flush - 3000, stamp)
            self.managers.append(manager)
        self.previous_flush = None
        self.workers = [asyncio.create_task(m.run()) for m in self.managers]
        log.info('Universe %s: %s', day, ','.join(symbols))

    def sample(self, stamp):
        if self.last_sample_second is not None and stamp - self.last_sample_second * 1000 > 5000:
            # Sleep/scheduler stalls can lose sampling even if buffered WS messages arrive afterward.
            for manager in self.managers:
                for topic in manager.desired:
                    self.event(topic, 'GAP', 'SAMPLER_PAUSE', self.last_sample_second * 1000, stamp)
                manager.request_reconnect('Sampler paused: fresh snapshots required')
            self.gaps['SAMPLER_PAUSE'] += 1
        for manager in self.managers:
            for topic in manager.desired:
                last = self.last.get(topic)
                if topic not in manager.active:
                    continue
                if last is None and stamp - self.observation_started.get(topic, stamp) <= 5000:
                    continue
                if last is None or stamp - last > 5000:
                    # Event streams may legitimately be silent. This is uncertainty, not invented zero flow.
                    event_stream = topic.startswith(('publicTrade.', 'allLiquidation.'))
                    changed = self.transition(topic, 'UNCERTAIN' if event_stream else 'GAP',
                                    'NO_EVENTS_OVER_5S' if event_stream else 'NO_DATA_OVER_5S',
                                    (last + 5000) if last else stamp)
                    if changed and topic.startswith('orderbook.'):
                        self.books[topic.rsplit('.', 1)[-1]].reset('No data over 5s')
                        manager.request_reconnect('Stale book: snapshot required')
        for row in self.trades.drain(stamp - 2000):
            row['quality'] = 'OBSERVED_EVENTS_ONLY'
            self.store.add('trades_1s', row)
        for symbol, second in self.trades.late:
            self.event(f'publicTrade.{symbol}', 'LATE_DATA', 'LATE_OR_REPLAYED_TRADE_NOT_MERGED', second, second + 1000)
        self.trades.late.clear()
        second = stamp // 1000
        if self.last_sample_second == second:
            return
        self.last_sample_second = second
        for rank, symbol in enumerate(self.symbols):
            topic = f'orderbook.50.{symbol}'
            if stamp - self.last.get(topic, 0) <= 5000 and (not self.slow_books or rank < 10 or second % 5 == 0):
                row = self.books[symbol].row(stamp)
                if row:
                    row['sampling_seconds'] = 5 if self.slow_books and rank >= 10 else 1
                    self.store.add('book_1s', row)
            values = self.tickers.get(symbol)
            if values and stamp - self.last.get(f'tickers.{symbol}', 0) <= 5000:
                self.store.add('ticker_1s', dict(symbol=symbol, timestamp=second * 1000,
                    received_at=self.last[f'tickers.{symbol}'], **{k: values.get(k) for k in TICKER_FIELDS},
                    exchange_timestamp=values.get('exchange_timestamp')))

    def size_today(self):
        folder = self.root / day_of(now_ms())
        return sum(p.stat().st_size for p in folder.glob('*.parquet')) if folder.exists() else 0

    def status(self):
        stamp = now_ms()
        elapsed = max(1, (stamp - self.day_measurement_start) / 1000)
        size = self.size_today()
        estimate = max(0, size - self.day_base_bytes) * 86400 / elapsed
        if elapsed >= 120 and estimate > 1_000_000_000 and not self.slow_books:
            self.slow_books = True
            log.warning('Projected >1GB/day; non-top10 book sampling reduced to 5s')
        value = dict(state=self.state, pid=os.getpid(), started_at=self.started, updated_at=stamp,
            symbols=self.symbols, connections=[m.status() for m in self.managers],
            messages_per_second=(self.messages - self.last_messages) / max(1, (stamp - self.last_status_at) / 1000),
            messages_total=self.messages, last_message_by_topic={t: self.last.get(t) for m in self.managers for t in sorted(m.desired)},
            coverage_state={t: dict(state=s[0], reason=s[1], since=s[2]) for t, s in self.coverage.items()},
            gaps_today=dict(self.gaps), bytes_today=size, estimated_bytes_per_day=round(estimate),
            free_disk_bytes=shutil.disk_usage(self.root).free, slow_books_outside_top10=self.slow_books,
            last_flush_ms=self.store.last_flush_ms or self.previous.get('last_flush_ms'),
            event_silence_is_not_proven_packet_loss=True)
        atomic_json(self.root / 'status.json', value)
        self.last_messages, self.last_status_at = self.messages, stamp
        return value

    async def run(self, seconds=None):
        last_flush = last_status = last_scanner_check = time.monotonic()
        stop_at = time.monotonic() + seconds if seconds else float('inf')
        async with BybitRESTClient(rate_limit_interval=.2, max_retries=5) as client:
            try:
                if shutil.disk_usage(self.root).free < 20 * 1024 ** 3:
                    self.state = 'STOPPED_LOW_DISK'
                    log.error('Recording not started: less than 20 GiB free')
                    return
                self.store.compact(day_of(now_ms()))
                await self.universe(client)
                next_day = datetime.now(timezone.utc).replace(hour=0, minute=5, second=0, microsecond=0)
                if next_day.timestamp() <= time.time():
                    next_day += timedelta(days=1)
                self.state = 'RECORDING'
                self.status()
                while time.monotonic() < stop_at:
                    for worker in self.workers:
                        if worker.done():
                            worker.result()
                            raise RuntimeError('Subscription worker unexpectedly exited')
                    if shutil.disk_usage(self.root).free < 20 * 1024 ** 3:
                        self.state = 'STOPPED_LOW_DISK'
                        log.error('Recording stopped: less than 20 GiB free')
                        break
                    stamp = now_ms()
                    if day_of(stamp) != self.gap_day:
                        self.gaps.clear(); self.gap_day = day_of(stamp)
                        self.day_base_bytes = 0
                        self.day_measurement_start = stamp
                    self.sample(stamp)
                    if time.monotonic() - last_flush >= 60:
                        self.checkpoint_coverage(stamp)
                        self.store.flush()
                        await asyncio.to_thread(self.store.compact, day_of(stamp))
                        last_flush = time.monotonic()
                    if time.monotonic() - last_status >= 30:
                        self.status(); last_status = time.monotonic()
                    if time.monotonic() - last_scanner_check >= 3600:
                        last_scanner_check = time.monotonic()
                        try:
                            await self.universe(client)
                        except Exception:
                            log.exception('Scanner coin check failed; retry in 1 h')
                    if time.time() >= next_day.timestamp():
                        try:
                            await self.universe(client, refresh=True)
                            next_day = datetime.now(timezone.utc).replace(hour=0, minute=5, second=0, microsecond=0) + timedelta(days=1)
                        except Exception:
                            log.exception('Universe refresh failed; retry in 60s')
                            next_day = datetime.now(timezone.utc) + timedelta(seconds=60)
                    await asyncio.sleep(max(.01, 1 - time.time() % 1))
            except Exception:
                self.state = 'FAILED'
                raise
            finally:
                for worker in self.workers:
                    worker.cancel()
                await asyncio.gather(*self.workers, return_exceptions=True)
                self.checkpoint_coverage(now_ms())
                if self.state != 'STOPPED_LOW_DISK':
                    self.store.flush()
                    if self.state != 'FAILED':
                        self.state = 'STOPPED'
                self.status()
