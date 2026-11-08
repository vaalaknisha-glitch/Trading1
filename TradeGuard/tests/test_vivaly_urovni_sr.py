"""Owner 8.11 15:11 PC «Шорт от уровня после роста» (urovni.RostFilter, engine.urovni_rost): the SHORT setups of «Уровни
v5т» taken on paper J only when the coin rose more than 26.4 % over 7 days and the zone is wider than 2.94 %. Same entry
and exits as V. Real only when ticked; «Авто» does not take it."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import urovni
from backend.vivaly.bars import C
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine, real_follows
from backend.vivaly.paper import Paper
from backend.vivaly.real import RealSettings

from tests.test_vivaly_urovni import SYM, live_with_zones, make_engine


def ring(rise_pct, days=8):
    """A minute ring of `days` days: flat at 100, then a straight rise to 100 + rise_pct over the last 7 days."""
    n = days * 1440
    tt = (10 ** 6 * 60 + np.arange(n) * 60).astype(np.int64)
    c = np.full(n, 100.0)
    k = urovni.RISE_MIN
    c[-k - 1:] = np.linspace(100.0, 100.0 + rise_pct, k + 1)
    xx = np.full((n, len(C)), np.nan)
    xx[:, C['open']] = xx[:, C['close']] = c
    xx[:, C['high']], xx[:, C['low']] = c * 1.001, c * 0.999
    return tt, xx


def short_setup(zw=4.0):
    zlo = 101.5
    return dict(symbol=SYM, d=-1, kind='limit', cfg='c0', t=10 ** 6 + 5, limit=102.0, tg=95.0, zlo=zlo,
                zhi=zlo * (1 + zw / 100), atr=0.02, w=6.0, ep=101.9, wait=30, touch14=0, vr=1.5, zw=zw)


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.urovni_sr_on() and not s.urovni_sr_in_auto
    a = s.urovni_sr_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('J', 100.0, 10, 1)
    assert (s.urovni_sr_rise_pct, s.urovni_sr_zone_pct) == (26.4, 2.94)
    assert not Settings(urovni=False).urovni_sr_on() and not Settings(urovni_sr=False).urovni_sr_on()
    assert RealSettings(strategy='urovni_sr').strategy == 'urovni_sr'
    assert RealSettings(strategy='some', strategies=['urovni_sr']).strategies == ['urovni_sr']
    paper = Paper(live_with_zones(s)[0].store, s)
    assert 'J' in paper.positions
    assert urovni.STRATEGY_SR in urovni.STRATEGIES       # the exits of V (urovni_exit)


def test_rise_7d_from_the_ring():
    tt, xx = ring(30.0)
    assert np.isclose(urovni.rise_7d(tt, xx, int(tt[-1])), 30.0)
    # a minute in the middle: only the closes up to it count
    mid = int(tt[-1]) - 1440 * 60
    assert urovni.rise_7d(tt, xx, mid) < 30.0
    # the ring does not reach 7 days back -> None
    tt2, xx2 = tt[-6 * 1440:], xx[-6 * 1440:]
    assert urovni.rise_7d(tt2, xx2, int(tt2[-1])) is None
    assert urovni.rise_7d(np.empty(0, np.int64), xx[:0], 0) is None


def test_rost_pass_rules():
    s = Settings()
    assert urovni.rost_pass(short_setup(4.0), 30.0, s) == (True, None)
    assert urovni.rost_pass(short_setup(4.0), 26.0, s)[0] is False          # rose too little
    assert urovni.rost_pass(short_setup(2.5), 50.0, s)[0] is False          # zone too narrow
    assert urovni.rost_pass(dict(short_setup(4.0), d=1), 50.0, s)[0] is False   # a long
    assert urovni.rost_pass(short_setup(4.0), None, s)[0] is False          # no 7 days of history
    g = short_setup(4.0)
    del g['zw']                                                             # zw from the zone itself
    assert urovni.rost_pass(g, 30.0, s)[0] is True


def fake_eng(s):
    calls = []

    async def enter(g, now, var=''):
        calls.append((g, var))
    eng = SimpleNamespace(settings=s, errors={}, enter_urovni=enter)
    return eng, calls


def test_urovni_rost_enters_only_after_a_rise():
    s = Settings()
    sr = urovni.RostFilter(live_with_zones(s)[0].store, s)

    async def run(rise):
        eng, calls = fake_eng(s)
        tt, xx = ring(rise)
        Engine.urovni_rost(eng, sr, short_setup(4.0), tt, xx, int(tt[-1]), int(tt[-1]) + 65)
        await asyncio.sleep(0)
        return eng, calls
    eng, calls = asyncio.run(run(35.0))
    ((g, var),) = calls
    assert var == 'sr' and np.isclose(g['rise7d'], 35.0) and not eng.errors
    eng, calls = asyncio.run(run(10.0))
    assert calls == [] and not eng.errors
    assert sr.recent[-1]['what'].startswith('рост за 7 дн')
    st = sr.status()
    day = next(iter(sr.stats.values()))              # the synthetic minute is in 1971: count by that day
    assert st['account'] == 'J' and day.get('pass') == 1 and day.get('skip') == 1


def setup_j(armed=False, strategy='urovni_sr', entered=None):
    s = Settings()
    u, tt, xx = live_with_zones(s)
    store = u.store
    paper = Paper(store, s)
    now = int(tt[-1]) + 65
    quotes = {SYM: dict(bid=101.3, ask=101.32, t=now)}
    eng = make_engine(s, store, paper, u, quotes, armed=armed, strategy=strategy,
                      entered=entered if entered is not None else [])
    eng.urovni_sr = urovni.RostFilter(store, s)
    g = dict(short_setup(4.0), rise7d=31.5)
    asyncio.run(Engine.enter_urovni(eng, g, now, var='sr'))
    return s, eng, paper, g


def test_paper_j_short_limit_only_on_j():
    s, eng, paper, g = setup_j()
    p = paper.positions['J'][SYM]
    assert p['side'] == 'SHORT' and p['pending'] and np.isclose(p['limit'], 102.0) and not eng.errors
    d = p['decision']
    assert d['strategy'] == 'urovni_sr' and d['rise7d'] == 31.5 and d['stop_pct'] == 8.0
    assert np.isclose(d['take_pct'], (1 - 95.0 / 102.0) * 100, atol=1e-3)
    for acc in ('V', 'X', 'U', 'Q'):
        assert SYM not in paper.positions.get(acc, {})


def test_real_only_when_ticked():
    for strategy, expect in (('auto', 0), ('urovni', 0), ('urovni_dv', 0), ('urovni_sr', 1)):
        entered = []
        setup_j(armed=True, strategy=strategy, entered=entered)
        assert len(entered) == expect, strategy
    entered = []
    setup_j(armed=True, strategy='some', entered=entered)
    assert entered == []
    s = Settings()
    eng = SimpleNamespace(settings=s, urovni_sr=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert real_follows(eng, 'urovni_sr') is False
