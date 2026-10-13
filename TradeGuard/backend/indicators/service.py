"""Bounded application cache; REST seeds once, kline events advance one bar."""
import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from backend.market.models import Candle
from .engine import IndicatorEngine


@dataclass
class Entry:
    engine: IndicatorEngine
    refreshed: float
    live_at: float = 0


class IndicatorCache:
    def __init__(self, rest, *, capacity: int = 16, refresh_seconds: float = 30):
        self.rest = rest
        self.capacity, self.refresh_seconds = capacity, refresh_seconds
        self.entries: OrderedDict[tuple[str, str], Entry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._pending: dict[tuple[str, str], dict] = {}

    @staticmethod
    def _seed(candles: list[Candle]) -> IndicatorEngine:
        engine = IndicatorEngine()
        for candle in candles:
            engine.update(candle)
        return engine

    @staticmethod
    def _confirmed(c: Candle) -> Candle:
        confirmed = c.timestamp.timestamp() + int(c.interval)*60 <= time.time()
        return c.model_copy(update={'confirmed': confirmed})

    async def get(self, symbol: str, interval: str, *, latest_live: dict | None = None):
        key = (symbol, interval)
        async with self._lock:
            now = time.monotonic()
            entry = self.entries.get(key)
            if entry is None or now-max(entry.refreshed, entry.live_at) >= self.refresh_seconds:
                self._pending[key] = {}
                try:
                    candles = await self.rest.get_klines(symbol, interval, limit=1000)
                    if not candles:
                        raise ValueError('No candles available for indicators')
                    candles = [self._confirmed(c) for c in candles]
                    # Re-seed after an idle period; live operation never replays history.
                    engine = await asyncio.to_thread(self._seed, candles)
                    pending = self._pending[key]
                    if latest_live is not None:
                        c = Candle.model_validate(latest_live)
                        # Events received during REST take precedence over the older argument.
                        pending.setdefault(c.timestamp, c)
                    for c in sorted(pending.values(), key=lambda c: c.timestamp):
                        if c.timestamp >= engine.last_candle.timestamp:
                            engine.update(c)
                    entry = Entry(engine, time.monotonic())
                    self.entries[key] = entry
                finally:
                    self._pending.pop(key, None)
            self.entries.move_to_end(key)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
            return list(entry.engine.snapshots)

    def push(self, candle: Candle):
        key = (candle.symbol, candle.interval)
        if key in self._pending:
            self._pending[key][candle.timestamp] = candle
        entry = self.entries.get(key)
        if entry is None:
            return
        last = entry.engine.last_candle
        if last is not None:
            if candle.timestamp < last.timestamp:
                # A correction to committed history needs a replay from REST.
                self.entries.pop(key, None)
                return
            expected = last.timestamp.timestamp() + int(candle.interval)*60
            if candle.timestamp.timestamp() > expected:
                self.entries.pop(key, None)  # Missing bars: next API request reseeds.
                return
        try:
            entry.engine.update(candle)
            entry.live_at = time.monotonic()
        except ValueError:
            self.entries.pop(key, None)

    def latest(self, symbol: str, interval: str):
        entry = self.entries.get((symbol, interval))
        return entry.engine.snapshots[-1].model_dump(mode='json') if entry and entry.engine.snapshots else None
