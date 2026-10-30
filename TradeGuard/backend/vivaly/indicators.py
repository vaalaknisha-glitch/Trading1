"""Vectorized causal indicators on 1-D numpy arrays (value at i uses data up to i only)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter1d
from scipy.signal import lfilter

NAN = np.nan


def shift(x, n):
    out = np.full_like(x, NAN, dtype=np.float64)
    if n < len(x):
        out[n:] = x[:len(x) - n]
    return out


def ema(x, n=None, alpha=None):
    """Exponential average; starts at the first finite value."""
    a = alpha if alpha is not None else 2.0 / (n + 1)
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, NAN)
    good = np.flatnonzero(np.isfinite(x))
    if not len(good):
        return out
    s = good[0]
    v = x[s:].copy()
    # gaps inside: carry last value so the filter never sees NaN
    bad = ~np.isfinite(v)
    if bad.any():
        idx = np.where(~bad, np.arange(len(v)), 0)
        np.maximum.accumulate(idx, out=idx)
        v = v[idx]
    y, _ = lfilter([a], [1, a - 1], v, zi=[v[0] * (1 - a)])
    out[s:] = y
    return out


def wilder(x, n):
    return ema(x, alpha=1.0 / n)


def rsum(x, n):
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    out = np.full_like(x, NAN)
    if len(x) >= n:
        out[n - 1:] = c[n:] - c[:-n]
    return out


def rmean(x, n):
    return rsum(x, n) / n


def rstd(x, n):
    m = rmean(x, n)
    m2 = rmean(np.asarray(x, dtype=np.float64) ** 2, n)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def _window(x, n, fn):
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, NAN)
    if len(x) >= n:
        out[n - 1:] = fn(sliding_window_view(x, n), axis=1)
    return out


def rmax(x, n):
    """Highest of the last n values, NaN when one of them is NaN. In O(len): owner 30.10 (CPU), ~40 % of the feature
    time was rmax / rmin over every minute of the ring, in the live round of every coin every minute."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, NAN)
    if len(x) >= n:
        bad = np.isnan(x)
        m = maximum_filter1d(np.where(bad, -np.inf, x), n, origin=(n - 1) // 2)
        m[rsum(bad, n) > 0] = NAN
        out[n - 1:] = m[n - 1:]
    return out


def rmin(x, n):
    return -rmax(-np.asarray(x, dtype=np.float64), n)


def rargmax_age(x, n):
    """Bars since the highest value in the window (0 = now)."""
    return _window(x, n, lambda w, axis: n - 1 - np.argmax(w, axis=axis))


def rargmin_age(x, n):
    return _window(x, n, lambda w, axis: n - 1 - np.argmin(w, axis=axis))


def rskew(x, n):
    m = rmean(x, n)
    s = rstd(x, n)
    m3 = rmean((np.asarray(x) - 0) ** 3, n)
    m2 = rmean(np.asarray(x) ** 2, n)
    third = m3 - 3 * m * m2 + 2 * m ** 3
    with np.errstate(all='ignore'):
        return np.where(s > 0, third / s ** 3, 0.0)


def rkurt(x, n):
    x = np.asarray(x, dtype=np.float64)
    m = rmean(x, n)
    s = rstd(x, n)
    m2, m3, m4 = rmean(x ** 2, n), rmean(x ** 3, n), rmean(x ** 4, n)
    fourth = m4 - 4 * m * m3 + 6 * m * m * m2 - 3 * m ** 4
    with np.errstate(all='ignore'):
        return np.where(s > 0, fourth / s ** 4 - 3, 0.0)


def rcorr(a, b, n):
    ma, mb = rmean(a, n), rmean(b, n)
    cov = rmean(np.asarray(a) * np.asarray(b), n) - ma * mb
    sa, sb = rstd(a, n), rstd(b, n)
    with np.errstate(all='ignore'):
        return np.where((sa > 0) & (sb > 0), cov / (sa * sb), NAN), np.where(sb > 0, cov / (sb * sb), NAN)


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.maximum(d, 0), n), wilder(np.maximum(-d, 0), n)
    with np.errstate(all='ignore'):
        return np.where(up + dn > 0, 100 * up / (up + dn), 50.0)


def true_range(h, l, c):
    pc = shift(c, 1)
    pc[0] = c[0]
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def adx(h, l, c, n=14):
    up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = wilder(true_range(h, l, c), n)
    with np.errstate(all='ignore'):
        pdi = np.where(atr > 0, 100 * wilder(pdm, n) / atr, 0.0)
        mdi = np.where(atr > 0, 100 * wilder(mdm, n) / atr, 0.0)
        dx = np.where(pdi + mdi > 0, 100 * np.abs(pdi - mdi) / (pdi + mdi), 0.0)
    return wilder(dx, n), pdi, mdi


def efficiency(c, n):
    change = np.abs(c - shift(c, n))
    path = rsum(np.abs(np.diff(c, prepend=c[0])), n)
    with np.errstate(all='ignore'):
        return np.where(path > 0, change / path, 0.0)


def streak(c):
    """Signed count of consecutive closes in the same direction (capped at 20); a flat close resets it."""
    d = np.sign(np.diff(c, prepend=c[0]))
    d[~np.isfinite(d)] = 0
    start = np.r_[True, d[1:] != d[:-1]]
    seg = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    count = np.arange(len(d)) - first[seg] + 1
    return np.clip(count * d, -20, 20)


def safe_div(a, b):
    with np.errstate(all='ignore'):
        return np.where(np.abs(b) > 0, a / b, NAN)
