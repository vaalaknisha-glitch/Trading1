"""Minute bars per coin: candle + taker flow + order book + derivatives, one row per minute.

The same rows feed live decisions and training, so the features are computed one way for both.
Files: data/vivaly/bars/<SYMBOL>/<YYYY-MM-DD>.npy, 1440 x len(COLS) float32, row = minute of the UTC day, NaN = unknown.
"""
import threading
import time
from pathlib import Path
import numpy as np
from .config import HOME

COLS = (
    'open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote',
    # order book (resting limit orders) at the end of the minute: spread, USDT in the best 5 and 20 levels (stream),
    # USDT within 50 / 100 bps of mid and the biggest wall (REST snapshot of 500 levels every few minutes)
    'spread_bps', 'bid_top5', 'ask_top5', 'bid_top20', 'ask_top20', 'bid_50', 'ask_50', 'bid_100', 'ask_100',
    'wall_bid_bps', 'wall_ask_bps', 'wall_ratio',
    # derivatives
    'funding_rate', 'premium', 'oi_value', 'top_pos_ratio', 'global_acc_ratio', 'liq_long_usdt', 'liq_short_usdt',
)
C = {name: i for i, name in enumerate(COLS)}
DAY = 86400


def day_name(day: int) -> str:
    return time.strftime('%Y-%m-%d', time.gmtime(day * DAY))


class BarStore:
    def __init__(self, root: Path | None = None):
        self.root = root or HOME / 'bars'
        # one lock per coin: several coins load at once in worker threads (27.10), and a day file being read while
        # another thread replaces it can fail on Windows or lose the other's rows
        self.locks: dict[str, threading.RLock] = {}
        self.guard = threading.Lock()

    def __getstate__(self):
        # sent to the training processes (train.coin_map): the locks belong to this process
        return {'root': self.root}

    def __setstate__(self, state):
        self.__init__(state['root'])

    def lock(self, symbol: str) -> threading.RLock:
        with self.guard:
            return self.locks.setdefault(symbol, threading.RLock())

    def path(self, symbol: str, day: int) -> Path:
        return self.root / symbol / (day_name(day) + '.npy')

    def read_day(self, symbol: str, day: int) -> np.ndarray:
        p = self.path(symbol, day)
        if p.exists():
            try:
                return np.load(p).astype(np.float64)
            except (OSError, ValueError):
                pass
        return np.full((1440, len(COLS)), np.nan)

    def write(self, symbol: str, t: np.ndarray, rows: np.ndarray, columns=COLS):
        """Merge rows (minute open times t, seconds) into the day files. NaN values never overwrite known ones."""
        with self.lock(symbol):
            self._write(symbol, t, rows, columns)

    def _write(self, symbol, t, rows, columns):
        t = np.asarray(t, dtype=np.int64)
        rows = np.asarray(rows, dtype=np.float64).reshape(len(t), len(columns))
        index = [C[c] for c in columns]
        for day in np.unique(t // DAY):
            mask = t // DAY == day
            data = self.read_day(symbol, int(day))
            minute = (t[mask] % DAY) // 60
            block = data[minute][:, index]
            new = rows[mask]
            block = np.where(np.isnan(new), block, new)
            data[np.ix_(minute, index)] = block
            p = self.path(symbol, int(day))
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f, data.astype(np.float32))
            tmp.replace(p)

    def blank(self, symbol: str, column: str, start: int, end: int, keep) -> int:
        """Set `column` to NaN in [start, end) except at the minutes in `keep` (seconds); only day files that change are
        rewritten. Returns the number of values removed."""
        with self.lock(symbol):
            return self._blank(symbol, column, start, end, keep)

    def _blank(self, symbol, column, start, end, keep):
        start, end = start // 60 * 60, end // 60 * 60
        keep = set(int(k) // 60 * 60 for k in keep)
        j, removed = C[column], 0
        for day in range(start // DAY, (end - 1) // DAY + 1) if end > start else ():
            p = self.path(symbol, day)
            if not p.exists():
                continue
            data = self.read_day(symbol, day)
            times = day * DAY + 60 * np.arange(len(data))
            drop = np.isfinite(data[:, j]) & (times >= start) & (times < end) & ~np.isin(times, list(keep))
            if not drop.any():
                continue
            data[drop, j] = np.nan
            removed += int(drop.sum())
            tmp = p.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f, data.astype(np.float32))
            tmp.replace(p)
        return removed

    def load(self, symbol: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Contiguous minute grid [start, end) (seconds, multiples of 60): times and rows (NaN where unknown)."""
        start, end = start // 60 * 60, end // 60 * 60
        days = range(start // DAY, (end - 1) // DAY + 1)
        with self.lock(symbol):
            data = np.concatenate([self.read_day(symbol, d) for d in days]) if end > start else np.empty((0, len(COLS)))
        t0 = days.start * DAY if end > start else start
        times = t0 + 60 * np.arange(len(data))
        keep = (times >= start) & (times < end)
        return times[keep], data[keep]

    def symbols(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir()) if self.root.exists() else []

    def last_minute(self, symbol: str, lookback_days: int = 3) -> int | None:
        """Open time of the newest minute with a close price, or None."""
        today = int(time.time()) // DAY
        for day in range(today, today - lookback_days - 1, -1):
            p = self.path(symbol, day)
            if not p.exists():
                continue
            data = self.read_day(symbol, day)
            known = np.flatnonzero(~np.isnan(data[:, C['close']]))
            if len(known):
                return day * DAY + int(known[-1]) * 60
        return None


def fill(rows: np.ndarray) -> np.ndarray:
    """Make a minute grid usable for indicators: prices carried forward, a missing minute = flat candle, no volume.
    Book and derivative columns are carried forward a limited time (they are snapshots), then stay NaN."""
    x = rows.copy()
    close = x[:, C['close']]
    idx = np.where(~np.isnan(close), np.arange(len(close)), 0)
    np.maximum.accumulate(idx, out=idx)
    filled = close[idx]
    missing = np.isnan(close)
    x[:, C['close']] = filled
    for name in ('open', 'high', 'low'):
        col = x[:, C[name]]
        col[missing] = filled[missing]
    for name in ('volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote', 'liq_long_usdt', 'liq_short_usdt'):
        col = x[:, C[name]]
        col[np.isnan(col)] = 0.0
    limits = {'bid_50': 6, 'ask_50': 6, 'bid_100': 6, 'ask_100': 6, 'wall_bid_bps': 6, 'wall_ask_bps': 6,
              'wall_ratio': 6, 'funding_rate': 600, 'oi_value': 60, 'top_pos_ratio': 60, 'global_acc_ratio': 60, 'premium': 10}
    for name in COLS[C['spread_bps']:]:
        if name in ('liq_long_usdt', 'liq_short_usdt'):
            continue
        x[:, C[name]] = ffill_limited(x[:, C[name]], limits.get(name, 5))
    return x


def ffill_limited(values: np.ndarray, limit: int) -> np.ndarray:
    known = ~np.isnan(values)
    idx = np.where(known, np.arange(len(values)), -1)
    np.maximum.accumulate(idx, out=idx)
    out = np.where(idx >= 0, values[np.maximum(idx, 0)], np.nan)
    age = np.arange(len(values)) - idx
    out[(idx < 0) | (age > limit)] = np.nan
    return out
