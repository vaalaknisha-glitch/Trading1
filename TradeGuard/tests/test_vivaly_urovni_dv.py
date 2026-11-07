"""Owner 8.11 00:23 PC «V+» / «X+» (urovni.DivFilter, engine.urovni_div): the setups of «Уровни v5т» (V+, paper U) and
of «Уровни v5т + стакан» (X+, paper Q) taken only when the RSI 14 of the 15-minute candles shows a divergence of the
trade's side on any of the last 6 closed candles (1.5 h). Real only when ticked; «Авто» does not take them."""
import asyncio

import numpy as np

from backend.vivaly import urovni
from backend.vivaly.bars import C
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper
from backend.vivaly.real import RealSettings

from tests.test_vivaly_urovni import SYM, live_with_zones, make_engine
from tests import test_vivaly_urovni_st as st_tests

ORIG_ENTER_ST = Engine.enter_urovni_st


def closes():
    """15-minute closes: a fast fall (RSI very low), a bounce, then a slow fall to a slightly lower low (RSI higher)."""
    return np.r_[np.full(30, 100.0) + np.sin(np.arange(30)) * 0.3, np.linspace(100, 90, 8), np.linspace(90, 95, 20),
                 np.linspace(95, 89.8, 18)]


def test_settings_accounts_and_real_choice():
    s = Settings()
    assert s.urovni_dv_on() and s.urovni_st_dv_on() and not s.urovni_dv_in_auto and not s.urovni_st_dv_in_auto
    for a, name in ((s.urovni_dv_account(), 'U'), (s.urovni_st_dv_account(), 'Q')):
        assert (a.name, a.margin, a.leverage, a.max_positions) == (name, 100.0, 10, 1)
    assert not Settings(urovni=False).urovni_dv_on() and not Settings(urovni=False).urovni_st_dv_on()
    for k in ('urovni_dv', 'urovni_st_dv'):
        assert RealSettings(strategy=k).strategy == k
        assert RealSettings(strategy='some', strategies=[k]).strategies == [k]
    paper = Paper(live_with_zones(s)[0].store, s)
    assert 'U' in paper.positions and 'Q' in paper.positions


def test_divergence_sides():
    c = closes()
    hit, r = urovni.divergence(c + 0.1, c - 0.1, c, 1)
    assert hit is True and r < 45
    assert urovni.divergence(c + 0.1, c - 0.1, c, -1)[0] is False
    m = 200 - c                                      # the mirror: a bearish divergence for a short
    assert urovni.divergence(m + 0.1, m - 0.1, m, -1)[0] is True
    plain = np.r_[np.full(30, 100.0), np.linspace(100, 95, 20), np.linspace(95, 85, 26)]     # a fall without divergence
    assert urovni.divergence(plain + 0.1, plain - 0.1, plain, 1)[0] is False
    assert urovni.divergence(c[:40] + 0.1, c[:40] - 0.1, c[:40], 1) == (None, None)         # too few candles


def test_div_at_uses_only_15m_candles_closed_by_the_signal_minute():
    c15 = closes()
    m0 = 1_000_000 // 15 * 15                        # an epoch-aligned start, minutes
    mins = np.arange(m0, m0 + 15 * len(c15))
    px = np.repeat(c15, 15)
    xx = np.full((len(mins), len(C)), np.nan)
    xx[:, C['open']] = xx[:, C['close']] = px
    xx[:, C['high']], xx[:, C['low']] = px + 0.1, px - 0.1
    tt = mins * 60
    last = int(mins[-1])                             # the last 15m candle closes with this minute
    assert urovni.div_at(tt, xx, last, 1)[0] is True
    xx2 = xx.copy()
    xx2[-15:, [C['close'], C['high'], C['low'], C['open']]] = 50.0      # a crash in a candle not closed yet: unseen
    assert urovni.div_at(tt, xx2, last - 1, 1) == urovni.div_at(tt, xx, last - 1, 1)


def setup_v(div, armed=False, strategy='urovni_dv', entered=None):
    s = Settings()
    u, tt, xx = live_with_zones(s)
    store = u.store
    paper = Paper(store, s)
    u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1])
    (g,) = u.minute(SYM, int(tt[-1]), tt, xx)
    now = int(tt[-1]) + 65
    quotes = {SYM: dict(bid=101.3, ask=101.32, t=now)}
    eng = make_engine(s, store, paper, u, quotes, armed=armed, strategy=strategy,
                      entered=entered if entered is not None else [])
    eng.urovni_dv = urovni.DivFilter(store, s, urovni.STRATEGY_DV)
    g = dict(g, div15=div, rsi15=33.3)
    if div:
        asyncio.run(Engine.enter_urovni(eng, g, now, var='dv'))
    return s, eng, paper, g


def test_v_plus_opens_paper_u_only():
    s, eng, paper, g = setup_v(True)
    p = paper.positions['U'][SYM]
    assert p['pending'] and np.isclose(p['limit'], urovni.limit_price(g)) and not eng.errors
    d = p['decision']
    assert d['strategy'] == 'urovni_dv' and d['div15'] is True and d['rsi15'] == 33.3
    assert SYM not in paper.positions['V'] and SYM not in paper.positions['Q']


def test_v_plus_real_only_when_ticked():
    entered = []
    setup_v(True, armed=True, strategy='auto', entered=entered)
    assert entered == []
    entered = []
    setup_v(True, armed=True, strategy='urovni', entered=entered)
    assert entered == []                             # V ticked is not V+
    entered = []
    setup_v(True, armed=True, strategy='urovni_dv', entered=entered)
    ((sym, side, stop_pct, dec),) = entered
    assert sym == SYM and dec['strategy'] == 'urovni_dv' and stop_pct == 8.0


def test_urovni_div_flags_the_setup():
    s, eng, paper, g = setup_v(False)
    eng.urovni_dv = urovni.DivFilter(eng.store, s, urovni.STRATEGY_DV)
    tt, xx = live_with_zones(s)[1:]
    out = Engine.urovni_div(eng, dict(g), tt, xx)
    assert isinstance(out['div15'], bool) and 'rsi15' in out and not eng.errors


def run_x(monkeypatch, div, thinned=True, x_on=True, **kw):
    """The book-filter setup of test_vivaly_urovni_st with «X+» on and the divergence flag given."""
    orig = ORIG_ENTER_ST

    async def patched(eng, g, now):
        eng.urovni_st_dv = urovni.DivFilter(eng.store, eng.settings, urovni.STRATEGY_STDV)
        if not x_on:
            eng.urovni_st = None
        return await orig(eng, dict(g, div15=div, rsi15=60.0), now)
    monkeypatch.setattr(Engine, 'enter_urovni_st', patched)
    return st_tests.setup(monkeypatch, thinned=thinned, lsr_down=False, **kw)


def test_x_plus_opens_q_only_with_the_divergence(monkeypatch):
    s, eng, paper, g = run_x(monkeypatch, True)
    assert SYM in paper.positions['X'] and SYM in paper.positions['Q'] and not eng.errors
    assert paper.positions['Q'][SYM]['decision']['strategy'] == 'urovni_st_dv'
    s, eng, paper, g = run_x(monkeypatch, False)
    assert SYM in paper.positions['X'] and SYM not in paper.positions['Q']


def test_x_plus_needs_the_book_filter_too(monkeypatch):
    s, eng, paper, g = run_x(monkeypatch, True, thinned=False)
    assert SYM not in paper.positions['X'] and SYM not in paper.positions['Q']


def test_x_plus_runs_without_x(monkeypatch):
    s, eng, paper, g = run_x(monkeypatch, True, x_on=False)
    assert SYM in paper.positions['Q'] and SYM not in paper.positions['X'] and not eng.errors
