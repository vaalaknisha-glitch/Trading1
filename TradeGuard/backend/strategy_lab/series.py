"""Read-only candle preparation and reusable causal indicator series."""
from bisect import bisect_right
from datetime import timedelta
from math import isfinite
from backend.market.models import Candle
from backend.indicators.common import State
from backend.indicators import trend, momentum, volatility
from .models import MINUTES, DEFAULTS, Source

FAMILIES = {'RSI': (momentum, 'rsi'), 'MACD': (momentum, 'macd'),
            'ADX': (trend, 'adx'), 'ATR': (volatility, 'atr'),
            'ATR_PERCENT': (volatility, 'atr_percent'),
            'BOLLINGER_BANDS': (volatility, 'bb'), 'BOLLINGER_BAND_WIDTH': (volatility, 'bb_width'),
            'DONCHIAN': (volatility, 'donchian')}


class SeriesCache:
    def __init__(self, candles: dict[str, list[Candle]]):
        self.bars = {}
        self.closes = {}
        self.cache = {}
        self.families = {}
        symbols = set()
        for tf, values in candles.items():
            step = timedelta(minutes=MINUTES[tf])
            bars = tuple(c.model_copy(deep=True) for c in values if c.confirmed)
            for i, c in enumerate(bars):
                symbols.add(c.symbol)
                if c.interval != str(MINUTES[tf]):
                    raise ValueError('Candle interval does not match timeframe')
                if not all(isfinite(v) for v in (c.open, c.high, c.low, c.close, c.volume)):
                    raise ValueError('Non-finite OHLCV')
                if c.low <= 0 or c.volume < 0 or c.low > min(c.open, c.close) or c.high < max(c.open, c.close):
                    raise ValueError('Invalid OHLCV')
                if i and c.timestamp - bars[i-1].timestamp != step:
                    raise ValueError('Unordered, duplicate or missing closed candle; repair cache first')
            self.bars[tf] = bars
            self.closes[tf] = tuple(c.timestamp + step for c in bars)
        if len(symbols) != 1:
            raise ValueError('Exactly one symbol required')
        self.symbol = next(iter(symbols))

    def series(self, source: Source):
        tf = source.timeframe
        params = DEFAULTS.get(source.indicator, {}) | source.parameters
        key = (tf, source.indicator, source.left_source, source.component, tuple(sorted(params.items())))
        if key in self.cache:
            return self.cache[key]
        bars = self.bars[tf]
        if source.left_source != 'indicator':
            result = [getattr(c, source.left_source) for c in bars]
        elif source.indicator == 'VOLUME':
            result = [c.volume for c in bars]
        elif source.indicator in ('EMA', 'VOLUME_SPIKE'):
            state, result = State(), []
            for c in bars:
                if source.indicator == 'EMA':
                    value = state.smooth('ema', c.close, int(params['period']))
                else:
                    average = state.sma('volume', c.volume, int(params['period']))
                    value = c.volume / average if average else None
                result.append(value)
        else:
            module, field = FAMILIES[source.indicator]
            family_key = (tf, module.__name__)
            if family_key not in self.families:
                state, snapshots = State(), []
                for c in bars:
                    snapshots.append(module.calculate(c, state))
                    state.previous = c
                    state.count += 1
                self.families[family_key] = snapshots
            if source.component:
                field = ('macd' if source.component == 'macd' else 'macd_' + source.component) if source.indicator == 'MACD' else field + '_' + source.component
            result = [getattr(s, field) for s in self.families[family_key]]
        self.cache[key] = tuple(result)
        return self.cache[key]

    def value(self, source: Source, at):
        times = self.closes[source.timeframe]
        index = bisect_right(times, at) - 1
        # Never forward-fill stale evidence after the supplied series ends.
        if index < 0 or at >= times[index] + timedelta(minutes=MINUTES[source.timeframe]):
            return None
        index -= source.shift
        return self.series(source)[index] if index >= 0 else None

    def matches(self, condition, at):
        left = self.value(condition, at)
        right = self.value(condition.right_source, at) if condition.right_source else condition.value
        if left is None or right is None:
            return False
        if condition.operator == 'GT':
            return left > right
        if condition.operator == 'LT':
            return left < right
        times = self.closes[condition.timeframe]
        index = bisect_right(times, at) - 1
        # A cross is an event on the left-source bar close, not an HTF level
        # that remains true throughout every lower-timeframe bar.
        if index < 1 or times[index] != at:
            return False
        previous = times[index-1]
        old_left = self.value(condition, previous)
        old_right = self.value(condition.right_source, previous) if condition.right_source else condition.value
        if old_left is None or old_right is None:
            return False
        return (old_left <= old_right and left > right) if condition.operator == 'CROSS_UP' else (old_left >= old_right and left < right)
