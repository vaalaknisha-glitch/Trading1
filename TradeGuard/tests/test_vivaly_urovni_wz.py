"""Owner 8.11 15:11 PC «V широкие зоны» (urovni.WideFilter, paper P): the setups of «Уровни v5т» taken only when the zone
is wider than urovni_wz_min_pct (2.67) % of the planned entry, like the check (zone high - zone low) / entry. The same
entry and exits as V; real only when ticked, «Авто» does not take it."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import urovni
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine, real_follows
from backend.vivaly.paper import Paper
from backend.vivaly.real import RealSettings

from tests.test_vivaly_urovni import SYM, live_with_zones, make_engine


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.urovni_wz_on() and not s.urovni_wz_in_auto and s.urovni_wz_min_pct == 2.67
    a = s.urovni_wz_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('P', 100.0, 10, 5)   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    assert not Settings(urovni=False).urovni_wz_on() and not Settings(urovni_wz=False).urovni_wz_on()
    assert RealSettings(strategy='urovni_wz').strategy == 'urovni_wz'
    assert RealSettings(strategy='some', strategies=['urovni_wz']).strategies == ['urovni_wz']
    assert 'P' in Paper(live_with_zones(s)[0].store, s).positions
    assert urovni.STRATEGY_WZ in urovni.STRATEGIES


def test_zone_width_of_the_planned_entry():
    g = dict(kind='limit', limit=100.0, ep=101.0, zlo=97.0, zhi=100.5)
    assert np.isclose(urovni.zone_width_entry(g), 3.5)
    g = dict(kind='market', ep=105.0, zlo=100.0, zhi=102.1)
    assert np.isclose(urovni.zone_width_entry(g), 2.0)


def routed(min_pct, armed=False, strategy='urovni', entered=None):
    """minute_urovni of a coin whose setup is a c0 limit, with «V широкие зоны» on at the threshold min_pct."""
    s = Settings(urovni_wz_min_pct=min_pct)
    u, tt, xx = live_with_zones(s)
    store = u.store
    paper = Paper(store, s)
    u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1])                       # the touch
    now = int(tt[-1]) + 65
    quotes = {SYM: dict(bid=101.3, ask=101.32, t=now)}
    eng = make_engine(s, store, paper, u, quotes, armed=armed, strategy=strategy,
                      entered=entered if entered is not None else [])
    eng.urovni_st = eng.urovni_dv = None
    eng.urovni_wz = urovni.WideFilter(store, s)
    eng.enter_urovni = lambda g, now, var='': Engine.enter_urovni(eng, g, now, var=var)
    u.need_disk = lambda sym: False
    ring = SimpleNamespace(peek=lambda: (tt, xx))

    async def go():
        Engine.minute_urovni(eng, SYM, int(tt[-1]) // 60 * 60 if int(tt[-1]) % 60 else int(tt[-1]), ring, now)
        await asyncio.sleep(0.01)
    asyncio.run(go())
    return s, eng, paper


def width():
    s = Settings()
    u, tt, xx = live_with_zones(s)
    u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1])
    (g,) = u.minute(SYM, int(tt[-1]), tt, xx)
    return urovni.zone_width_entry(g)


def test_wide_zone_opens_p_and_v():
    w = width()
    s, eng, paper = routed(w - 0.01)
    assert SYM in paper.positions['V'] and SYM in paper.positions['P'] and not eng.errors
    p = paper.positions['P'][SYM]
    assert p['pending'] and p['decision']['strategy'] == 'urovni_wz' and np.isclose(p['decision']['zw_e'], w, atol=1e-3)
    (day,) = eng.urovni_wz.stats.values()      # by the day of the minute
    assert day.get('wide') == 1 and 'skip' not in day


def test_narrow_zone_opens_only_v():
    w = width()
    s, eng, paper = routed(w + 0.01)
    assert SYM in paper.positions['V'] and SYM not in paper.positions['P'] and not eng.errors
    st = eng.urovni_wz.status()
    assert list(eng.urovni_wz.stats.values()) == [{'skip': 1}] and 'зона' in st['recent'][-1]['what']


def test_real_only_when_ticked():
    w = width()
    for strat, want in (('auto', []), ('urovni', ['urovni']), ('urovni_wz', ['urovni_wz'])):
        entered = []
        routed(w - 0.01, armed=True, strategy=strat, entered=entered)
        assert [d['strategy'] for *_, d in entered] == want, strat
    eng = SimpleNamespace(settings=Settings(), urovni_wz=object(),
                          real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert not real_follows(eng, 'urovni_wz')
