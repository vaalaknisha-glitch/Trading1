"""Incremental selected features, using the research engine's indicator primitives."""
from collections import deque
from math import fsum, isfinite
import numpy as np
from backend.indicators.common import State
from backend.indicators import volatility
from backend.market.models import Candle
from backend.structure.models import StructureConfig
from backend.structure.swings import confirm_swings
from ..evolution.space import rule_mask


def divide(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


class Frame:
    def __init__(self, size):
        self.size = size
        self.state = State()
        self.history = deque(maxlen=288)
        self.candles = deque(maxlen=7)
        self.support = None
        self.current = {}

    def append(self, rows):
        opened = rows[0][0]
        close = rows[-1][4]
        volume = float(np.sum([r[5] for r in rows]))
        trades = float(np.sum([r[6] for r in rows]))
        c = Candle(symbol='ADAUSDT', interval=str(self.size), timestamp=opened*1000,
                   open=rows[0][1], high=max(r[2] for r in rows), low=min(r[3] for r in rows),
                   close=close, volume=volume, confirmed=True)
        v = volatility.calculate(c, self.state)
        self.state.previous = c
        self.state.count += 1
        self.candles.append(c)
        for swing in confirm_swings(self.candles, StructureConfig()):
            if swing.side == 'LOW':
                self.support = swing.price
        p = 'f_5m_' if self.size == 5 else 'f_1h_'
        out = {p+'atr_fraction': divide(v.atr, close),
               p+'confirmed_low_distance_atr': divide(close-self.support, v.atr) if self.support else None,
               p+'donchian_low_distance_atr': divide(close-v.donchian_low, v.atr) if v.donchian_low else None}
        h = list(self.history)
        for n in (3, 12, 72, 288):
            prior = h[-n:]
            ready = len(prior) == n
            out[p+f'rvol_{n}'] = divide(volume, fsum(r[2] for r in prior)/n) if ready else None
            out[p+f'trade_intensity_{n}'] = divide(trades, fsum(r[3] for r in prior)/n) if ready else None
            out[p+f'distance_prior_low_{n}'] = divide(close-min(r[0] for r in prior), v.atr) if ready else None
            out[p+f'distance_prior_high_{n}'] = divide(close-max(r[1] for r in prior), v.atr) if ready else None
        self.history.append((c.low, c.high, volume, trades))
        self.current = out


class Features:
    def __init__(self):
        self.frames = {n: Frame(n) for n in (5, 60)}
        self.pending = {n: [] for n in self.frames}
        self.last_minute = None
        self.previous = None
        self.latest = None

    def append(self, row):
        row = [float(v) for v in row]
        t, o, h, l, c, vol, trades, buy = row
        if not all(isfinite(v) for v in row) or t % 60 or l <= 0 or l > min(o, c) or h < max(o, c) or vol < 0 or trades < 0 or not 0 <= buy <= vol+1e-6:
            raise ValueError('INVALID_MINUTE')
        if self.last_minute is None and t % 3600:
            raise ValueError('UNALIGNED_START')
        if self.last_minute is not None and t != self.last_minute+60:
            raise ValueError('MINUTE_GAP_OR_DUPLICATE')
        for n, frame in self.frames.items():
            self.pending[n].append(row)
            if (t+60) % (n*60) == 0:
                frame.append(self.pending[n])
                self.pending[n] = []
        self.last_minute = t
        if (t+60) % 300 == 0:
            self.previous = self.latest
            self.latest = {'timestamp': t+60, 'close': c,
                           **self.frames[5].current, **self.frames[60].current}
            return self.latest
        return None

    def matches(self, groups):
        if not self.previous or not self.latest:
            return False
        names = sorted({a['feature'] for group in groups for a in group})
        x = np.array([[s.get(n) for n in names] for s in (self.previous, self.latest)], dtype=float)
        times = np.array([self.previous['timestamp'], self.latest['timestamp']])
        return bool(rule_mask(x, names, groups, times)[-1])
