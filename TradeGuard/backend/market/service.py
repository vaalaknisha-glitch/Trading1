"""Shared application market state. Public data only."""
import asyncio
import time
from datetime import datetime, timezone
from .subscriptions import SubscriptionManager
from backend.indicators.service import IndicatorCache
from backend.structure.service import StructureService
from backend.orderflow.service import EvidenceService
from backend.patterns.service import PatternService
from backend.shadow.recorder import ShadowRecorder
from backend.shadow.simulator import ShadowSimulator
from backend.shadow.planner import ShadowPlanner
from backend.shadow.watcher import ShadowWatcher
from backend.journal.storage import JournalStore
from backend.journal.service import JournalService
from backend.risk.service import RiskService
from backend.position.service import PositionService
from .storage import locked
from .normalizer import normalize_ticker, normalize_kline
from .logging import get_logger

log = get_logger(__name__)

class MarketService:
    def __init__(self, rest, store):
        self.rest, self.store = rest, store
        self.instruments = []
        self.tickers = {}
        self.raw_tickers = {}
        self.candles = {}
        self.watchers = {}
        self.rest_status = 'connecting'
        self.rest_error = None
        self.rest_latency = None
        self.storage_error = None
        self.manager = SubscriptionManager(self.on_message)
        self.indicators = IndicatorCache(rest)
        self.structure = StructureService(rest)
        self.evidence = EvidenceService(rest, store.root / 'evidence' / 'phase4.sqlite', self.raw_tickers, self.structure)
        self.shadow = ShadowRecorder(store.root / 'shadow' / 'signals.sqlite')
        self.shadow_simulator = ShadowSimulator(self.shadow)
        self.shadow_planner = ShadowPlanner(self.shadow)
        self.patterns = PatternService(self)
        self.shadow_watcher = ShadowWatcher(self)
        self.journal = JournalService(JournalStore(store.root / 'journal' / 'phase6.sqlite'))
        self.risk = RiskService(self,self.journal)
        self.positions = PositionService(self,self.risk,self.journal)

    def topics(self):
        topics = {f'tickers.{i.symbol}' for i in self.instruments}
        topics.update(f'kline.{interval}.{symbol}' for symbol, interval in self.watchers.values())
        self.manager.set_topics(topics)

    async def persist(self, candles):
        try:
            await asyncio.to_thread(self.store.write, candles)
            self.storage_error = None
        except Exception as exc:
            self.storage_error = str(exc)
            log.error('storage_write_failed', error=str(exc))

    async def on_message(self, message):
        topic = message['topic']
        if topic.startswith('tickers.'):
            symbol = topic.split('.')[1]
            data = message.get('data') or {}
            previous = {} if message.get('type') == 'snapshot' else self.raw_tickers.get(symbol, {})
            merged = {**previous, **data, 'symbol': symbol, '_received_at': time.time()}
            self.raw_tickers[symbol] = merged
            if merged.get('lastPrice'):
                self.tickers[symbol] = normalize_ticker(merged, timestamp=message.get('ts')).model_dump(mode='json')
                if 'lastPrice' in data and self.shadow_simulator.enabled and symbol in self.shadow_simulator.active_symbols:
                    ticker = self.tickers[symbol]
                    await asyncio.to_thread(self.shadow_simulator.observe_price, symbol, ticker['last_price'],
                        datetime.fromisoformat(ticker['timestamp'].replace('Z','+00:00')))
        elif topic.startswith('kline.'):
            _, interval, symbol = topic.split('.')
            for row in message.get('data', []):
                candle = normalize_kline(row, symbol=symbol, interval=interval, confirmed=False)
                self.candles[(symbol, interval)] = candle.model_dump(mode='json')
                self.indicators.push(candle)
                self.structure.push(candle)
                if candle.confirmed: await self.persist([candle])

    async def refresh(self):
        while True:
            try:
                started = time.monotonic()
                self.instruments = await self.rest.get_instruments()
                page = await self.rest.request('/v5/market/tickers', {'category': 'linear'})
                eligible = {i.symbol for i in self.instruments}
                for raw in page.get('list', []):
                    symbol = raw['symbol']
                    if symbol in eligible and (symbol not in self.tickers or not self.manager.connected):
                        self.tickers[symbol] = normalize_ticker(raw).model_dump(mode='json')
                        self.raw_tickers[symbol] = {**raw, '_received_at': time.time()}
                self.rest_latency = round((time.monotonic() - started) * 1000, 1)
                self.rest_status, self.rest_error = 'online', None
                self.topics()
            except Exception as exc:
                self.rest_status, self.rest_error = 'offline', str(exc)
                log.warning('rest_refresh_failed', error=str(exc))
            await asyncio.sleep(30)

    @locked
    def storage_status(self):
        import polars as pl
        try:
            self.store.root.mkdir(parents=True, exist_ok=True)
            count, latest = 0, None
            for path in self.store.root.glob('symbol=*/*.parquet'):
                row = pl.scan_parquet(path).select(pl.len().alias('count'), pl.col('timestamp').max()).collect().row(0)
                count += row[0]
                if row[1] is not None: latest = max(latest, row[1]) if latest else row[1]
            return dict(status='offline' if self.storage_error else 'online', candle_count=count,
                        latest_candle_timestamp=latest.isoformat() if latest else None, error=self.storage_error)
        except Exception as exc:
            return dict(status='offline', candle_count=None, latest_candle_timestamp=None, error=str(exc))

    async def status(self):
        return dict(api='online', rest=dict(status=self.rest_status, latency_ms=self.rest_latency, error=self.rest_error),
                    websocket=self.manager.status(), storage=await asyncio.to_thread(self.storage_status), evidence=self.evidence.status())
