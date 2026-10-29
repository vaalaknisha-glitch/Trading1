"""Owner 29.10 (audit П4): the entry round's features in separate processes give exactly the rows of the threads."""
import asyncio
import numpy as np
from types import SimpleNamespace
from backend.vivaly import engine as engine_mod, rowpool
from backend.vivaly.bars import C, COLS
from backend.vivaly.config import Settings
from backend.vivaly.engine import Ring


def ring(seed, n=1440 * 2, t0=1_790_000_000 // 60 * 60):
    rng = np.random.default_rng(seed)
    t = t0 + 60 * np.arange(n, dtype=np.int64)
    x = np.full((n, len(COLS)), np.nan)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    x[:, C['open']], x[:, C['close']], x[:, C['high']], x[:, C['low']] = c, c, c * 1.001, c * 0.999
    for k in ('volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote', 'oi_value'):
        x[:, C[k]] = rng.random(n) * 1000
    x[100:110, C['close']] = np.nan                                  # a hole, carried forward in ref_close
    return Ring(1440 * 2, t, x)


def stub(rings, processes):
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.rings, e.errors, e.procs = rings, {}, None
    e.settings = Settings(history_days=2, feature_processes=processes)
    e.pool = engine_mod.ThreadPoolExecutor(2)
    return e


def same(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert (ra is None) == (rb is None)
        if ra is not None:
            assert ra[0] == rb[0] and ra[2:] == rb[2:]
            np.testing.assert_array_equal(ra[1], rb[1])


def test_processes_give_the_rows_of_the_threads():
    rings = {s: ring(i) for i, s in enumerate(['BTCUSDT', 'ETHUSDT', 'AUSDT', 'BUSDT'])}
    coins = ['AUSDT', 'BUSDT', 'BTCUSDT']
    threads = asyncio.run(stub(rings, 0).market_rows(coins))
    e = stub(rings, 2)
    procs = asyncio.run(e.market_rows(coins))
    assert e.procs is not None and not e.errors
    same(threads, procs)
    e.procs.shutdown()


def test_rewritten_ring_is_dropped_not_mixed():
    r = ring(7)
    spec = r.spec()
    for k in range(1441):                                            # fills the spare day: the ring moves its rows back
        row = np.full(len(COLS), np.nan)
        row[C['close']] = 1.0
        r.append(int(r.last) + 60, row)
    assert r.spec()[4] == spec[4] + 1
    assert rowpool.shared_row(spec, None, None) is None
    got = rowpool.shared_row(r.spec(), None, None)
    assert got is not None and got[3] == r.last


def test_replaced_ring_is_skipped():
    r = ring(3)
    spec = r.spec()
    del r                                                            # history reloaded: the old block is gone
    assert rowpool.shared_row(spec, None, None) is None
