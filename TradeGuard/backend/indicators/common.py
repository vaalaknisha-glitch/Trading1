"""Bounded rolling state and SMA-seeded recursive smoothing primitives."""
from collections import deque
from dataclasses import dataclass, field
from math import fsum
from backend.market.models import Candle


@dataclass
class State:
    previous: Candle | None = None
    count: int = 0
    windows: dict[str, deque] = field(default_factory=dict)
    smoothers: dict[str, float] = field(default_factory=dict)
    values: dict = field(default_factory=dict)

    def window(self, key: str, value: float | None, period: int) -> list[float] | None:
        window = self.windows.setdefault(key, deque(maxlen=period))
        # Undefined intermediate values break a contiguous warm-up window.
        if value is None:
            window.clear()
            return None
        window.append(value)
        return list(window) if len(window) == period else None

    def sma(self, key: str, value: float | None, period: int) -> float | None:
        window = self.window(key, value, period)
        return fsum(window) / period if window is not None else None

    def smooth(self, key: str, value: float | None, period: int, *, wilder=False) -> float | None:
        if value is None:
            return None
        if key not in self.smoothers:
            seed = self.sma('seed:' + key, value, period)
            if seed is None:
                return None
            self.smoothers[key] = seed
        else:
            alpha = 1 / period if wilder else 2 / (period + 1)
            self.smoothers[key] += alpha * (value - self.smoothers[key])
        return self.smoothers[key]


def true_range(candle: Candle, previous: Candle | None) -> float:
    if previous is None:
        return candle.high - candle.low
    return max(candle.high - candle.low, abs(candle.high - previous.close), abs(candle.low - previous.close))


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator != 0 else None
