"""Owner 25.11.2026 «Поджатие (ProScalping)» (podzhatie.py, step 42 v1): paper PZ only (real never takes it)."""
import numpy as np
import pytest

from backend.vivaly import config, engine as engine_mod, podzhatie as P, real
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store

Q = P.Q15
T0 = 1_700_000_000 // Q * Q


def bars(side=1, brk=True, squeeze=True, touches=True):
    """Impulse 24 h (+8 %), then a flat 24 h window with touches of its high and a squeeze, then the break bar."""
    C = np.full(2 * P.W + 2, 100.0)
    C[P.W + 2:] = np.linspace(100.0, 108.0, P.W)                       # the impulse before the window
    lo, hi = 107.0, 108.5
    w = np.empty(P.W)
    th = P.W // 3
    w[:th] = np.where(np.arange(th) % 6 < 3, lo + 0.1, hi - 0.1)       # first third: wide swings
    w[th:2 * th] = 107.8
    w[2 * th:] = np.where(np.arange(P.W - 2 * th) % 6 < 3, 107.9, hi - 0.1) if squeeze else w[:P.W - 2 * th]
    C = np.concatenate([C, w, [109.5 if brk else 108.0]])
    if side < 0:
        C = 216.0 - C
    H, L = C + 0.05, C - 0.05
    i0 = 2 * P.W + 2
    if touches:
        k = i0 + np.arange(0, P.W, 8)
        if side > 0:
            H[k] = hi
        else:
            L[k] = 216.0 - hi
    if side > 0:
        H[i0:i0 + th:6], L[i0 + 3:i0 + th:6] = hi, lo
    else:
        L[i0:i0 + th:6], H[i0 + 3:i0 + th:6] = 216.0 - hi, 216.0 - lo
    T = T0 + Q * np.arange(len(C))
    return T, H, L, C


def test_signal_long_short_and_misses():
    for side in (1, -1):
        T, H, L, C = bars(side)
        g = P.signal(T, H, L, C, len(C) - 1)
        assert g is not None and g['side'] == side and g['touches'] >= 2 and g['sq'] <= 0.8
        assert (g['stop'] < g['level'] < g['close']) if side > 0 else (g['stop'] > g['level'] > g['close'])
    T, H, L, C = bars(1, brk=False)
    assert P.signal(T, H, L, C, len(C) - 1) is None                    # no close beyond the level
    T, H, L, C = bars(1, squeeze=False)
    assert P.signal(T, H, L, C, len(C) - 1) is None                    # no squeeze
    T, H, L, C = bars(1)
    C2 = C.copy()
    C2[:2 * P.W + 2] = 108.0                                           # no impulse before the window
    assert P.signal(T, H, L, C2, len(C2) - 1) is None


def test_stop_and_leverage():
    g = dict(side=1, stop=99.9)
    assert P.stop_from(g, 100.0) == 100.0 - 0.3                        # at least 0.3 %
    assert P.stop_from(dict(side=1, stop=101.0), 100.0) is None
    s = Settings()
    rt, mm = s.round_trip_cost(), s.maintenance_margin
    assert P.leverage_for(2.0, rt, mm) == 10
    lev = P.leverage_for(15.0, rt, mm)
    assert lev < 10 and 0.15 + rt < 1 / lev - mm and not 0.15 + rt < 1 / (lev + 1) - mm
    assert P.leverage_for(99.0, rt, mm) == 1


@pytest.mark.clean_panel
def test_account_paper_only():
    s = Settings()
    a = s.podz_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('PZ', 100.0, 10, 10)
    assert 'podzhatie' not in config.REAL_ACTIVE
    if s.podz_on():
        assert 'PZ' in Paper(Store(':memory:'), s).accounts
    assert 'PZ' not in Paper(Store(':memory:'), Settings(podzhatie=False)).accounts


def test_trade_own_leverage_half_and_be():
    s = Settings()
    paper = Paper(Store(':memory:'), s)
    paper.accounts['PZ'] = s.podz_account()
    paper.positions.setdefault('PZ', {})
    stop_pct = 15.0
    assert paper.can_open('PZ', 'ABCUSDT', stop_pct, T0) == 'stop beyond liquidation'      # at 10x
    lev = P.leverage_for(stop_pct, s.round_trip_cost(), s.maintenance_margin)
    dec = dict(target='scalp15', strategy=P.STRATEGY, market=True, stop_pct=stop_pct, fixed_take_pct=6 * stop_pct,
               take_pct=6 * stop_pct, leverage=lev, r_v=15.0, entry_v=100.0, hold_min=P.HOLD_MIN)
    p = paper.open('PZ', 'ABCUSDT', 'LONG', 100.0, 100.0, stop_pct, T0, dec)
    assert p and p['leverage'] == lev and p['liquidation'] < p['stop']
    assert p['qty'] * p['entry'] == 100.0 * lev or abs(p['qty'] * p['entry'] - 100.0 * lev) < 1e-6
    R = p['decision']['r_v']
    assert P.manage(p, 100.0 + 0.5 * R, 99.0) == []
    acts = P.manage(p, p['entry'] + 1.01 * R, 99.0)
    assert acts == [('be', p['entry'])]
    acts = P.manage(p, p['entry'] + 3.01 * R, 99.0)
    assert [a[0] for a in acts] == ['half']
    assert P.manage(p, p['entry'] + 5 * R, 99.0) == []


@pytest.mark.clean_panel
def test_real_never_follows_podzhatie():
    eng = engine_mod.Engine.__new__(engine_mod.Engine)
    eng.settings = Settings()
    eng.podz = object()
    assert 'podzhatie' not in engine_mod.real_rules(eng)
    assert not real.real_allowed(dict(strategy='podzhatie'))         # the hard list refuses it at the order itself
