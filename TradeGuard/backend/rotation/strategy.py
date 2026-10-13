"""Pure signal functions (numpy only). Same code for live PAPER and historical replay.

closes: 2-D array [day, symbol] of daily closes (UTC day close), NaN where unavailable.
Only rows <= t are ever read for a decision at day t (causal).
"""
from __future__ import annotations

import numpy as np

from .config import RotationConfig


def pct_rank(values: np.ndarray) -> np.ndarray:
    """Percentile rank with average ties, like pandas rank(pct=True); NaN stays NaN."""
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values)
    v = values[ok]
    n = v.size
    if n == 0:
        return out
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(n)
    sv = v[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    out[ok] = ranks / n
    return out


def eligible(closes: np.ndarray, t: int, universe: np.ndarray, first_idx: np.ndarray, cfg: RotationConfig) -> np.ndarray:
    """Symbols that may be held at day t: in universe, traded today, listed > min_age days."""
    age_ok = (t - first_idx) >= cfg.min_age_days
    return universe & np.isfinite(closes[t]) & age_ok


def volatility(closes: np.ndarray, t: int, window: int) -> np.ndarray:
    if t < window:
        return np.full(closes.shape[1], np.nan)
    seg = np.log(closes[t - window:t + 1])
    r = np.diff(seg, axis=0)
    with np.errstate(invalid="ignore"):
        vol = np.std(r, axis=0, ddof=1)
    vol[~np.isfinite(r).all(axis=0)] = np.nan
    vol[vol <= 0] = np.nan
    return vol


def normalize(w: np.ndarray, gross: float = 1.0) -> np.ndarray:
    s = np.abs(w).sum()
    return w * (gross / s) if s > 0 else np.zeros_like(w)


def tranche_weights(closes: np.ndarray, t: int, universe: np.ndarray, first_idx: np.ndarray,
                    cfg: RotationConfig) -> np.ndarray:
    """Market-neutral momentum blend at day t; gross exposure 1 (before leverage)."""
    elig = eligible(closes, t, universe, first_idx, cfg)
    inv_vol = 1.0 / volatility(closes, t, cfg.vol_window)
    if cfg.selection == "count":
        return _count_weights(closes, t, elig, inv_vol, cfg)
    parts = []
    for L in cfg.lookbacks:
        if t < L:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.log(closes[t] / closes[t - L])
        score[~elig] = np.nan
        rk = pct_rank(score)
        side = np.where(rk >= 1 - cfg.quantile, 1.0, 0.0) - np.where(rk <= cfg.quantile, 1.0, 0.0)
        w = np.nan_to_num(side * inv_vol)
        parts.append(normalize(w))
    if not parts:
        return np.zeros(closes.shape[1])
    return normalize(np.mean(parts, axis=0))


def _count_weights(closes, t, elig, inv_vol, cfg) -> np.ndarray:
    """Long the n strongest / short the n weakest by the average percentile rank of the lookback returns."""
    if any(t < L for L in cfg.lookbacks):
        return np.zeros(closes.shape[1])
    ranks = []
    for L in cfg.lookbacks:
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = np.log(closes[t] / closes[t - L])
        sc[~elig] = np.nan
        ranks.append(pct_rank(sc))
    score = np.mean(ranks, axis=0)              # NaN if any window is missing
    ok = np.flatnonzero(np.isfinite(score) & np.isfinite(inv_vol))
    n = cfg.n_per_side
    if ok.size < 2 * n:
        return np.zeros(closes.shape[1])
    order = ok[np.argsort(-score[ok], kind="mergesort")]
    w = np.zeros(closes.shape[1])
    w[order[:n]] = inv_vol[order[:n]]
    w[order[-n:]] = -inv_vol[order[-n:]]
    return normalize(w)


def rebalances_today(day_number: int, tranche: int, cfg: RotationConfig) -> bool:
    """Tranche o is refreshed every rebalance_days, offsets spread evenly across the period."""
    offset = tranche * cfg.rebalance_days // cfg.tranches
    return (day_number + offset) % cfg.rebalance_days == 0


def last_rebalance_index(day_numbers: np.ndarray, t: int, tranche: int, cfg: RotationConfig) -> int:
    for i in range(t, max(-1, t - cfg.rebalance_days), -1):
        if rebalances_today(int(day_numbers[i]), tranche, cfg):
            return i
    return t
