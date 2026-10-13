"""Feature computation in numpy (no pandas), identical to the research definitions (hybrid.py).
All inputs are arrays of CLOSED 5-minute bars, oldest first; the decision bar is the last element."""
from __future__ import annotations

import math

import numpy as np

FEATURES = ['r1h', 'r15m', 'r4h_prior', 'r24h_prior', 'z1h', 'dist_7d_high', 'dist_7d_low', 'btc_1h', 'btc_24h',
            'vol_ratio', 'taker_buy_1h', 'taker_buy_15m', 'trades_ratio', 'oi_chg_1h', 'oi_chg_24h', 'oi_to_vol',
            'ls_acc', 'ls_acc_chg_1h', 'top_pos', 'top_pos_chg_1h', 'taker_ratio_1h', 'funding', 'book_imb_1',
            'book_thin_1', 'book_slope']
WEEK = 2016
NEED = WEEK + 1          # bars needed for the 7-day return-volatility window


def _r(a: np.ndarray, i: int, j: int) -> float:
    """a[i] / a[j] - 1, NaN-safe, j may be negative (out of range -> NaN)."""
    if j < 0 or i < 0:
        return math.nan
    x, y = a[i], a[j]
    return float(x / y - 1) if np.isfinite(x) and np.isfinite(y) and y != 0 else math.nan


def _div(a: float, b: float) -> float:
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b != 0 else math.nan


def _win(a: np.ndarray, i: int, n: int) -> np.ndarray | None:
    """a[i-n+1 .. i] if fully available and finite (pandas rolling(min_periods=n) semantics), else None."""
    if i - n + 1 < 0:
        return None
    w = a[i - n + 1:i + 1]
    return w if np.all(np.isfinite(w)) else None


def quick_trigger(close: np.ndarray, qvol: np.ndarray) -> tuple[float, float]:
    """(1h return, 1h volume ratio) for the last bar — cheap pre-filter for candidates."""
    i = len(close) - 1
    r1h = _r(close, i, i - 12)
    q = _win(qvol, i, 12); base = _win(qvol, i, WEEK)
    vr = _div(q.sum(), base.mean() * 12) if q is not None and base is not None else math.nan
    return r1h, vr


def book_depth(bids: np.ndarray, asks: np.ndarray, pct: float) -> tuple[float, float]:
    """Cumulative notional (price*qty) within pct of the mid price on each side: (bid side, ask side).
    bids/asks: arrays [[price, qty], ...] best first."""
    if len(bids) == 0 or len(asks) == 0:
        return math.nan, math.nan
    mid = (bids[0, 0] + asks[0, 0]) / 2
    b = bids[bids[:, 0] >= mid * (1 - pct)]
    a = asks[asks[:, 0] <= mid * (1 + pct)]
    return float((b[:, 0] * b[:, 1]).sum()), float((a[:, 0] * a[:, 1]).sum())


def compute(k: dict[str, np.ndarray], m: dict[str, np.ndarray], btc_close: np.ndarray, funding: float,
            book: dict[str, float]) -> dict[str, float]:
    """k: close, qvol, taker_buy_q, trades (aligned bars). m: oi, oi_value, ls_acc, top_pos, taker_ratio
    aligned to the same bars (NaN where unknown). btc_close aligned to the same bars.
    book: bp1, bm1, bp5, bm5 (absolute notional)."""
    c = k["close"]; q = k["qvol"]; tb = k["taker_buy_q"]; tr = k["trades"]
    i = len(c) - 1
    f: dict[str, float] = {}
    f["r1h"] = _r(c, i, i - 12)
    f["r15m"] = _r(c, i, i - 3)
    f["r4h_prior"] = _r(c, i - 12, i - 60)
    f["r24h_prior"] = _r(c, i - 12, i - 300)
    vol = math.nan
    if i - WEEK >= 0:
        seg = c[i - WEEK:i + 1]
        if np.all(np.isfinite(seg)) and np.all(seg > 0):
            vol = float(np.std(np.diff(np.log(seg)), ddof=1) * math.sqrt(12))
    f["z1h"] = _div(f["r1h"], vol)
    w = _win(c, i, WEEK)
    f["dist_7d_high"] = float(c[i] / w.max() - 1) if w is not None else math.nan
    f["dist_7d_low"] = float(c[i] / w.min() - 1) if w is not None else math.nan
    f["btc_1h"] = _r(btc_close, i, i - 12)
    f["btc_24h"] = _r(btc_close, i, i - 288)
    q12 = _win(q, i, 12); qw = _win(q, i, WEEK)
    q1h = float(q12.sum()) if q12 is not None else math.nan
    f["vol_ratio"] = _div(q1h, qw.mean() * 12) if qw is not None else math.nan
    t12 = _win(tb, i, 12)
    f["taker_buy_1h"] = _div(t12.sum(), q1h) if t12 is not None else math.nan
    t3 = _win(tb, i, 3); q3 = _win(q, i, 3)
    f["taker_buy_15m"] = _div(t3.sum(), q3.sum()) if t3 is not None and q3 is not None else math.nan
    n12 = _win(tr, i, 12); nw = _win(tr, i, WEEK)
    f["trades_ratio"] = _div(n12.sum(), nw.mean() * 12) if n12 is not None and nw is not None else math.nan
    oi = m["oi"]
    f["oi_chg_1h"] = _r(oi, i, i - 12)
    f["oi_chg_24h"] = _r(oi, i - 12, i - 300)
    f["oi_to_vol"] = _div(m["oi_value"][i], q1h)
    la = m["ls_acc"]; tp = m["top_pos"]
    f["ls_acc"] = float(la[i]) if np.isfinite(la[i]) else math.nan
    f["ls_acc_chg_1h"] = float(la[i] - la[i - 12]) if i >= 12 and np.isfinite(la[i]) and np.isfinite(la[i - 12]) else math.nan
    f["top_pos"] = float(tp[i]) if np.isfinite(tp[i]) else math.nan
    f["top_pos_chg_1h"] = float(tp[i] - tp[i - 12]) if i >= 12 and np.isfinite(tp[i]) and np.isfinite(tp[i - 12]) else math.nan
    trw = _win(m["taker_ratio"], i, 12)
    f["taker_ratio_1h"] = float(trw.mean()) if trw is not None else math.nan
    f["funding"] = float(funding) if funding is not None and np.isfinite(funding) else math.nan
    bp1, bm1, bp5, bm5 = (abs(book.get(x, math.nan)) for x in ("bp1", "bm1", "bp5", "bm5"))
    f["book_imb_1"] = _div(bp1 - bm1, bp1 + bm1)
    f["book_thin_1"] = _div(bp1 + bm1, q1h)
    f["book_slope"] = _div(bp5 + bm5, bp1 + bm1)
    return f
