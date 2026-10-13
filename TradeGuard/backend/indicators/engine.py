"""Identical causal state transitions for historical batches and live revisions."""
from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from math import isfinite
from backend.market.models import Candle
from .common import State
from .models import IndicatorSnapshot
from . import trend, momentum, volatility, volume


class IndicatorEngine:
    def __init__(self, *, retain: int = 1000):
        if retain < 1:
            raise ValueError('retain must be positive')
        self._state = State()
        self._before_last = State()
        self._last: Candle | None = None
        self._start = None
        self.snapshots: deque[IndicatorSnapshot] = deque(maxlen=retain)

    @property
    def last_candle(self) -> Candle | None:
        return self._last.model_copy() if self._last is not None else None

    def update(self, candle: Candle) -> IndicatorSnapshot:
        # Reject malformed input before mutating any state. Missing OHLCV is not zero.
        numbers = [candle.open, candle.high, candle.low, candle.close, candle.volume]
        if any(x is None or not isfinite(x) for x in numbers):
            raise ValueError('OHLCV must be finite and non-null')
        if candle.volume < 0 or candle.low > min(candle.open, candle.close) or candle.high < max(candle.open, candle.close) or candle.low > candle.high:
            raise ValueError('Invalid OHLCV bounds or negative volume')
        last = self._last
        if last is not None:
            if (candle.symbol, candle.interval) != (last.symbol, last.interval):
                raise ValueError('One engine per symbol and interval')
            if candle.timestamp < last.timestamp:
                raise ValueError('Historical corrections require replay; out-of-order candle')
            if candle == last:
                return self.snapshots[-1]
        revision = last is not None and candle.timestamp == last.timestamp
        base = self._before_last if revision else self._state
        working = deepcopy(base)
        start = self._start or candle.timestamp
        result = IndicatorSnapshot(symbol=candle.symbol, interval=candle.interval,
                                   timestamp=candle.timestamp, close=candle.close, confirmed=candle.confirmed,
                                   bars_processed=working.count+1, history_start=start,
                                   trend=trend.calculate(candle, working),
                                   momentum=momentum.calculate(candle, working),
                                   volatility=volatility.calculate(candle, working),
                                   volume=volume.calculate(candle, working),
                                   vwap_session_complete=working.values.get('vwap-complete', False))
        working.previous = candle.model_copy()
        working.count += 1
        self._before_last, self._state = base, working
        self._last, self._start = candle.model_copy(), start
        if revision:
            self.snapshots[-1] = result
        else:
            self.snapshots.append(result)
        return result


def calculate_batch(candles: Iterable[Candle]) -> list[IndicatorSnapshot]:
    """Input must be chronological and unique. Output has one snapshot per bar."""
    engine = IndicatorEngine(retain=1)
    output = []
    for candle in candles:
        if engine.last_candle is not None and candle.timestamp <= engine.last_candle.timestamp:
            raise ValueError('Batch candles must have strictly increasing timestamps')
        output.append(engine.update(candle))
    return output
