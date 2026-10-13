"""Trend family: moving averages, Wilder DMI/ADX and Supertrend(10,3)."""
from backend.market.models import Candle
from .common import State, true_range
from .models import TrendIndicators


def calculate(c: Candle, state: State) -> TrendIndicators:
    averages = {f'ema_{n}': state.smooth(f'ema:{n}', c.close, n) for n in (9, 20, 50, 100, 200)}
    averages.update({f'sma_{n}': state.sma(f'sma:{n}', c.close, n) for n in (50, 200)})
    previous = state.previous
    plus_di = minus_di = adx = None
    if previous is not None:
        up, down = c.high - previous.high, previous.low - c.low
        plus = state.smooth('dm+', up if up > down and up > 0 else 0, 14, wilder=True)
        minus = state.smooth('dm-', down if down > up and down > 0 else 0, 14, wilder=True)
        tr = state.smooth('dmi-tr', true_range(c, previous), 14, wilder=True)
        if tr is not None:
            plus_di = 100 * plus / tr if tr else 0.0
            minus_di = 100 * minus / tr if tr else 0.0
            total = plus_di + minus_di
            dx = 100 * abs(plus_di - minus_di) / total if total else 0.0
            adx = state.smooth('adx', dx, 14, wilder=True)

    atr = state.smooth('st-atr', true_range(c, previous), 10, wilder=True)
    supertrend = None
    if atr is not None:
        upper, lower = (c.high + c.low) / 2 + 3 * atr, (c.high + c.low) / 2 - 3 * atr
        old = state.values.get('supertrend')
        if old is None:
            is_up = False
        else:
            old_upper, old_lower, old_up = old
            upper = upper if upper < old_upper or previous.close > old_upper else old_upper
            lower = lower if lower > old_lower or previous.close < old_lower else old_lower
            is_up = c.close >= lower if old_up else c.close > upper
        supertrend = lower if is_up else upper
        state.values['supertrend'] = (upper, lower, is_up)
    return TrendIndicators(**averages, plus_di=plus_di, minus_di=minus_di, adx=adx, supertrend=supertrend)
