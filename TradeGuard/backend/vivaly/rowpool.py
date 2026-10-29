"""Features of the entry round in separate processes (owner 29.10, audit П4).

The round computed the features of ~100 coins in 4 threads of the scanner process: ~14 s after the minute close
(29.10, rounds.log timing), because Python runs one thread at a time. Now each coin's minutes live in shared memory
(SharedRing) and Settings.feature_processes worker processes compute the rows side by side: the same function on the
same minutes, so the same numbers as before, only sooner.

A worker copies the coin's minutes (and BTC / ETH) out of shared memory and computes features.compute on them. The ring
counts its rewrites (once a day it moves its rows back to the start); if that happened while a worker copied, the
row is dropped for this round instead of being computed from mixed minutes.
"""
import numpy as np
from multiprocessing import shared_memory
from .bars import C, COLS
from . import features

MINUTE = 60


class SharedRing:
    """Shared-memory arrays of a Ring: rewrite counter, minute times, minute rows. spec() tells a worker where they are."""

    def __init__(self, cap):
        self.cap = cap
        self.shm = shared_memory.SharedMemory(create=True, size=8 + cap * 8 + cap * len(COLS) * 8)
        self.gen, self.t, self.x = views(self.shm.buf, cap)
        self.gen[0] = 0

    def close(self):
        self.gen = self.t = self.x = None        # the views must go before the block is closed
        try:
            self.shm.close()
            self.shm.unlink()
        except (OSError, BufferError):
            pass


def views(buf, cap):
    gen = np.ndarray((1,), np.int64, buf, 0)
    t = np.ndarray((cap,), np.int64, buf, 8)
    x = np.ndarray((cap, len(COLS)), np.float64, buf, 8 + cap * 8)
    return gen, t, x


def attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)     # Python 3.13+: the worker never unlinks it
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def copy(spec):
    """(times, rows) of a ring from its spec (name, cap, n, size, gen); None if it was rewritten meanwhile."""
    name, cap, n, size, gen = spec
    shm = attach(name)
    try:
        g, t, x = views(shm.buf, cap)
        a = max(0, n - size)
        out = t[a:n].copy(), x[a:n].copy()
        same = int(g[0]) == gen
        del g, t, x
    finally:
        shm.close()
    return out if same else None


def ref_close(rt, rx, times):
    """Close of BTC / ETH (ring times rt, rows rx) on the coin's minute grid, carried forward over holes."""
    out = np.full(len(times), np.nan)
    if not len(rt):
        return out
    pos = (times - rt[0]) // MINUTE
    ok = (pos >= 0) & (pos < len(rt))
    out[ok] = rx[pos[ok], C['close']]
    known = np.isfinite(out)
    idx = np.where(known, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


def row(t, x, btc, eth):
    """Features of the coin's last closed minute: (names, row, close, minute) or None (short history / no close).
    btc / eth: (times, rows) of their rings or None."""
    if len(t) < 1440 or not np.isfinite(x[-1, C['close']]):
        return None
    ref = lambda r: None if r is None else ref_close(r[0], r[1], t)
    names, m = features.compute(t, x, [len(t) - 1], ref(btc), ref(eth))
    return names, m[0], float(x[-1, C['close']]), int(t[-1])


def shared_row(spec, btc_spec, eth_spec):
    """Worker side of row(): the rings come from shared memory. None when a ring was rewritten while copied, or
    replaced meanwhile (history reloaded: its old block is gone)."""
    try:
        got = copy(spec)
        if got is None:
            return None
        btc = copy(btc_spec) if btc_spec else None
        eth = copy(eth_spec) if eth_spec else None
    except FileNotFoundError:
        return None
    if (btc_spec and btc is None) or (eth_spec and eth is None):
        return None
    return row(*got, btc, eth)


def warm(_=None):
    """Started in every worker right after the scanner starts, so the first entry round does not wait for the
    imports (numpy, scipy, the feature code: ~15 s on a fresh process)."""
    return True
