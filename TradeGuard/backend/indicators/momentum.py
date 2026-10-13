"""Momentum family. Percent oscillators use a 0..100 scale where applicable."""
from math import fsum
from backend.market.models import Candle
from .common import State, ratio
from .models import MomentumIndicators


def calculate(c: Candle, state: State) -> MomentumIndicators:
    p = state.previous
    rsi = None
    if p is not None:
        delta = c.close - p.close
        gain = state.smooth('rsi-gain', max(delta, 0), 14, wilder=True)
        loss = state.smooth('rsi-loss', max(-delta, 0), 14, wilder=True)
        if gain is not None:
            rsi = 50.0 if gain == loss == 0 else (100.0 if loss == 0 else 100 - 100 / (1 + gain / loss))
    rsi_window = state.window('stoch-rsi', rsi, 14)
    stochastic = None
    if rsi_window is not None:
        span = max(rsi_window) - min(rsi_window)
        stochastic = 100 * (rsi - min(rsi_window)) / span if span else None
    k = state.sma('stoch-k', stochastic, 3)
    d = state.sma('stoch-d', k, 3)
    fast = state.smooth('macd-fast', c.close, 12)
    slow = state.smooth('macd-slow', c.close, 26)
    macd = fast - slow if slow is not None else None
    signal = state.smooth('macd-signal', macd, 9)

    typical = (c.high + c.low + c.close) / 3
    typical_window = state.window('cci', typical, 20)
    cci = None
    if typical_window is not None:
        mean = fsum(typical_window) / 20
        deviation = fsum(abs(x - mean) for x in typical_window) / 20
        cci = (typical - mean) / (0.015 * deviation) if deviation else None
    closes = state.window('roc', c.close, 13)
    roc = 100 * (c.close / closes[0] - 1) if closes is not None and closes[0] else None
    highs, lows = state.window('wr-high', c.high, 14), state.window('wr-low', c.low, 14)
    wr = None
    if highs is not None:
        value = ratio(max(highs) - c.close, max(highs) - min(lows))
        wr = -100 * value if value is not None else None

    mfi = None
    if p is not None:
        previous_typical = (p.high + p.low + p.close) / 3
        flow = typical * c.volume
        positive = state.window('mfi+', flow if typical > previous_typical else 0, 14)
        negative = state.window('mfi-', flow if typical < previous_typical else 0, 14)
        if positive is not None:
            pos, neg = fsum(positive), fsum(negative)
            mfi = 100 * pos / (pos + neg) if pos + neg else None
    return MomentumIndicators(rsi=rsi, stoch_rsi_k=k, stoch_rsi_d=d, macd=macd,
                              macd_signal=signal, macd_histogram=macd-signal if signal is not None else None,
                              cci=cci, roc=roc, williams_r=wr, mfi=mfi)
