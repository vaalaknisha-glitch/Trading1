"""Owner 6.11 16:35 PC «Уровни v5т + стакан» (urovni.BookFilter, engine.enter_urovni_st): the setups of «Уровни v5т»
taken on paper X (and real when ticked) only when the ±1 % book on the side the price has to go to thinned over 5 min
before the signal and / or the top traders cut their long/short ratio over the hour before the touch (urovni_st_mode)."""
import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import book_depth, engine as engine_mod, urovni
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper
from backend.vivaly.real import RealSettings

from tests.test_vivaly_urovni import SYM, live_with_zones, make_engine


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.urovni_st_on() and s.urovni_st_mode == 'any' and not s.urovni_st_in_auto
    a = s.urovni_st_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('X', 100.0, 10, 5)   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    assert not Settings(urovni=False).urovni_st_on()                  # needs the setups of «Уровни v5т»
    assert RealSettings(strategy='urovni_st').strategy == 'urovni_st'
    assert RealSettings(strategy='some', strategies=['urovni_st']).strategies == ['urovni_st']


def test_book_change_strictly_before_the_signal_minute():
    sig = 1000                                     # signal minute; snapshots every 30 s
    t = np.arange((sig - 20) * 60, (sig + 2) * 60, 30.0)
    v = np.full(len(t), 100.0)
    v[t >= (sig - 2) * 60] = 80.0                  # thinned 2 min before the signal
    v[t >= sig * 60] = 10.0                        # inside / after the signal minute: never used
    assert math.isclose(urovni.book_change((t, v), sig), math.log(80 / 100))
    assert urovni.book_change((t[t < (sig - 3) * 60], v[t < (sig - 3) * 60]), sig) is None    # stale (> 180 s)
    assert urovni.book_change(([], []), sig) is None


def test_lsr_change_known_at_the_touch():
    touch = 10_000                                 # minute
    rows = [dict(timestamp=(touch - 5 - 5 * k) * 60000, longShortRatio=str(2.0 - 0.01 * (12 - k))) for k in range(20)]
    rows.append(dict(timestamp=(touch - 4) * 60000, longShortRatio='9.9'))     # not known yet at the touch (ts + 5 > touch)
    ch = urovni.lsr_change(rows, touch)
    assert math.isclose(ch, (2.0 - 0.12) / 2.0 - 1)     # the newest row (k=0) vs 12 rows (60 min) before
    assert urovni.lsr_change(rows[:5], touch) is None


@pytest.mark.parametrize('boch,lsr,mode,ok', [
    (-0.05, 0.01, 'any', True), (0.01, -0.01, 'any', True), (0.01, 0.01, 'any', False), (None, None, 'any', False),
    (-0.05, 0.01, 'both', False), (-0.05, -0.01, 'both', True), (-0.05, None, 'book', True), (0.0, -0.01, 'book', False)])
def test_book_pass_modes(boch, lsr, mode, ok):
    assert urovni.book_pass(boch, lsr, mode) is ok


def setup(monkeypatch, thinned, lsr_down, strategy='urovni_st', armed=False, entered=None, mode='any'):
    s = Settings(urovni_st_mode=mode)
    u, tt, xx = live_with_zones(s)
    store = u.store
    paper = Paper(store, s)
    u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1])
    (g,) = u.minute(SYM, int(tt[-1]), tt, xx)
    now = int(tt[-1]) + 65
    quotes = {SYM: dict(bid=101.3, ask=101.32, t=now)}
    eng = make_engine(s, store, paper, u, quotes, armed=armed, strategy=strategy, entered=entered if entered is not None else [])
    eng.urovni_st = urovni.BookFilter(store, s)
    eng.enter_urovni = lambda g, now, var='': Engine.enter_urovni(eng, g, now, var)
    sig = int(g['t'])
    bt = np.arange((sig - 30) * 60, sig * 60, 30.0)
    bv = np.where(bt >= (sig - 3) * 60, 70.0 if thinned else 130.0, 100.0)

    def recent(symbol, seconds=1800, now=None, out=None):
        assert symbol == SYM
        return {1.0: (bt, bv, np.ones(len(bt))), -1.0: (bt, bv * 0 + 100.0, np.ones(len(bt)))}
    monkeypatch.setattr(book_depth, 'recent', recent)
    touch = sig - int(g.get('wait') or 0)
    rows = [dict(timestamp=(touch - 5 - 5 * k) * 60000, longShortRatio=str(1.5 + (0.01 if lsr_down else -0.01) * k))
            for k in range(30)]

    async def get(path, weight=1, **params):
        assert path == '/futures/data/topLongShortPositionRatio' and params['symbol'] == SYM
        return rows
    eng.feed.get = get
    asyncio.run(Engine.enter_urovni_st(eng, g, now))
    return s, eng, paper, g


def test_passes_and_opens_paper_x_with_the_same_entry_as_v(monkeypatch):
    s, eng, paper, g = setup(monkeypatch, thinned=True, lsr_down=False)
    p = paper.positions['X'][SYM]
    assert p['pending'] and np.isclose(p['limit'], urovni.limit_price(g)) and not eng.errors
    d = p['decision']
    assert d['strategy'] == 'urovni_st' and d['book5'] < urovni.BOOK_THR and d['st_mode'] == 'any'
    assert SYM not in paper.positions['V']         # only X: V opens from its own call
    assert eng.urovni_st.stats and list(eng.urovni_st.stats.values())[0].get('pass') == 1


def test_top_traders_alone_pass_in_any_not_in_both(monkeypatch):
    s, eng, paper, g = setup(monkeypatch, thinned=False, lsr_down=True)
    assert SYM in paper.positions['X'] and paper.positions['X'][SYM]['decision']['lsr60'] < urovni.LSR_THR
    s, eng, paper, g = setup(monkeypatch, thinned=False, lsr_down=True, mode='both')
    assert SYM not in paper.positions['X']


def test_skipped_when_neither(monkeypatch):
    s, eng, paper, g = setup(monkeypatch, thinned=False, lsr_down=False)
    assert SYM not in paper.positions['X'] and not eng.errors
    assert eng.urovni_st.recent[-1]['what'] == 'фильтр не пройден'


def test_real_only_when_ticked(monkeypatch):
    entered = []
    setup(monkeypatch, thinned=True, lsr_down=True, strategy='auto', armed=True, entered=entered)
    assert entered == []                           # «Авто» does not take it
    entered = []
    setup(monkeypatch, thinned=True, lsr_down=True, strategy='urovni_st', armed=True, entered=entered)
    ((sym, side, stop_pct, dec),) = entered
    assert sym == SYM and dec['strategy'] == 'urovni_st' and stop_pct == 8.0
