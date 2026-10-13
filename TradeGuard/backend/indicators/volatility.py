"""Volatility family: Wilder ATR14, BB(20,2), KC(EMA20,ATR20,2), DC20."""
from math import fsum, sqrt
from backend.market.models import Candle
from .common import State, true_range
from .models import VolatilityIndicators


def calculate(c: Candle, state: State) -> VolatilityIndicators:
    tr = true_range(c, state.previous)
    atr = state.smooth('atr', tr, 14, wilder=True)
    closes = state.window('bb', c.close, 20)
    middle = upper = lower = width = None
    if closes is not None:
        middle = fsum(closes) / 20
        sd = sqrt(fsum((x-middle)**2 for x in closes) / 20)
        upper, lower = middle + 2*sd, middle - 2*sd
        width = 100 * (upper-lower) / middle if middle else None
    kc_middle = state.smooth('kc-ema', c.close, 20)
    kc_atr = state.smooth('kc-atr', tr, 20, wilder=True)
    highs, lows = state.window('dc-high', c.high, 20), state.window('dc-low', c.low, 20)
    return VolatilityIndicators(atr=atr, atr_percent=100*atr/c.close if atr is not None and c.close else None,
                                bb_upper=upper, bb_middle=middle, bb_lower=lower, bb_width=width,
                                keltner_upper=kc_middle+2*kc_atr if kc_atr is not None else None,
                                keltner_middle=kc_middle,
                                keltner_lower=kc_middle-2*kc_atr if kc_atr is not None else None,
                                donchian_high=max(highs) if highs is not None else None,
                                donchian_low=min(lows) if lows is not None else None)
