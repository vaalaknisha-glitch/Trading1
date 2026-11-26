"""Owner 20.11.2026 04:07 PC «Треугольник v61: возврат к дальнему уровню» (treug_v61.py = the research code, treug.py, engine
treug_boundary / treug_watch / treug_place / treug_15): paper T6 = the limit on the far level, stop -9 %, take, 3 days,
break-even + trailing by the zone levels; real = the limit and the take only, no stop of the strategy (only the emergency stop
before the liquidation), no timer, no trailing. «Треугольник v35 / p72» (TR, treug_p72.py) is gone."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import config, engine as engine_mod, real as real_mod, treug, treug_v61 as V
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'
HERE = Path(__file__).parent
# the research 5-minute files (08.2025-11.2026), on the PC and in the project files; the check is skipped without them
DIRS = [os.environ.get('TREUG_5M_DIR', ''), r'E:\VivaBook\research\figury_programma\data5m_all', '/mnt/project-files/v61/data5m']


def _data(coin):
    for d in DIRS:
        p = Path(d) / f'{coin}.npy' if d else None
        if p and p.exists():
            return np.load(p)
    return None


def test_core_gives_the_research_trades():
    """prog33 g66 (p13_CRV.pkl) and v61s9.py «S9» after the v61 ban gave these (fixtures_treug61, 20.11): every g66 fill, and
    every v61 trade (fill bar, far level, result, exit reason, exit time) must be the same with the bot's code."""
    B = _data('CRV')
    if B is None:
        pytest.skip('no research 5m file here')
    want = json.loads((HERE / 'fixtures_treug61' / 'v61_CRV.json').read_text())
    recs, out = V.replay(B)
    assert len(recs) == len(want['g66'])
    assert np.allclose(np.array([[r['t'], r['en'], r['tk']] for r in recs]), np.array(want['g66']), rtol=0, atol=1e-12)
    got = {(r['tn'], r['e']): r for r in out if 'e' in r}
    assert set(got) == {(w['tn'], w['e']) for w in want['v61']}
    for w in want['v61']:
        g = got[(w['tn'], w['e'])]
        assert np.isclose(g['U'], w['U'], atol=1e-12) and np.isclose(g['S9']['u'], w['u'], atol=1e-9)
        assert g['S9']['c'] == w['c'] and g['S9']['tx'] == w['tx']
    assert not {(b['tn'], b['e']) for b in want['banned']} & set(got)


def test_settings_account_and_real_list():      # owner 27.11: conserved in production; checked as if live (conftest)
    s = Settings()
    assert s.treug and s.treug_on() and not s.treug_in_auto and s.treug_hold_min == 3 * 24 * 60
    a = s.treug_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('T6', 100.0, 10, 10)
    assert V.VERSION == 'v61' and V.STOP_PCT == 9.0 and V.G66 == (37, 43, 47, 50, 56, 57, 59, 62, 64, 65, 66)
    assert 'TR' not in Paper(Store(':memory:'), s).accounts and 'T6' in Paper(Store(':memory:'), s).accounts
    assert 'treug' in config.REAL_ACTIVE and real_mod.real_allowed(dict(strategy='treug'))
    assert RealSettings(strategy='some', strategies=['treug']).strategies == ['treug']


def rec(sd=1, en=100.0, tk=110.0, a=5.0, tn=1_790_000_000 // 3600 * 3600, ln=None, zn=None):
    """A g66 signal: long, flat side 100, far zone 96..96.5 (U = 96 for a long), levels between."""
    return dict(sd=sd, en=en, tk=tk, a=a, tn=tn, t=tn + 3600, ln=ln or [tn - 86400, 104.0, -1e-5], hgt=1.0, a0=tn - 86400,
                Lv=en, zn=zn if zn is not None else [[96.0, 96.5, 3], [101.5, 102.0, 4], [104.0, 104.5, 3]])


def test_watch_touch_bounce_limit_fill():
    w = V.Watch(rec())
    assert w.U == 96.0 and w.lv == [101.75, 104.25] and np.isclose(w.stop0, 96.0 * 0.91)
    t = w.rec['tn']
    assert w.step(t, 101, 99, 100) is None                     # not at U yet
    assert w.step(t + 900, 100, 95.9, 96.2) == 'touch'         # the first touch: no entry
    assert w.step(t + 1800, 97.0, 96.1, 96.8) is None          # 0.2 AD away only
    assert w.step(t + 2700, 97.6, 96.6, 97.4) == 'place'       # 0.32 AD away: the limit on U
    assert w.phase == 'limit' and w.until() > t + 2700
    assert w.step(t + 3600, 97.5, 95.98, 96.5) == 'fill' and w.e == t + 3600


def test_watch_drops_break_apex_line_and_take():
    w = V.Watch(rec()); t = w.rec['tn']
    w.step(t, 100, 95.9, 96.2); w.step(t + 900, 97.6, 96.6, 97.4)
    assert w.step(t + 1800, 97, 94.2, 95) == 'drop' and 'пробит' in w.why       # 0.36 AD under U before the fill
    w = V.Watch(rec(tk=100.5)); t = w.rec['tn']
    assert w.step(t, 100.6, 99.5, 100.2) == 'drop' and 'тейка' in w.why         # the take came before the level
    w = V.Watch(rec(ln=[1_790_000_000 // 3600 * 3600 - 86400, 104.0, -1e-3]))  # the line reaches U soon: apex
    t = w.rec['tn']
    w.step(t, 100, 95.9, 96.2); w.step(t + 900, 97.6, 96.6, 97.4)
    assert t + 1800 > w.ta_raw and w.step(t + 1800, 97, 95.9, 96.5) == 'drop' and 'вершины' in w.why
    w = V.Watch(rec()); t = w.rec['tn']                         # an hour closed 2 AD above the falling line
    w.step(t, 100, 95.9, 96.2); w.step(t + 900, 97.6, 96.6, 97.4)
    assert w.step(t + 1800, 98, 97, 97.5) is None              # no fill, not the hour's last quarter
    line = w.rec['ln'][1] + w.rec['ln'][2] * (t + 2700 - w.rec['ln'][0])
    assert w.step(t + 2700, line + 12, 97, line + 11) == 'drop' and 'наклонной' in w.why
    assert V.Watch(rec(zn=[])).phase == 'drop'                 # no far level: no trade


def test_trail_break_even_then_levels():
    lv = [101.75, 104.25]
    assert V.trail(lv, 0, 101.0, 96.0, 87.36, 1, 5.0) == (0, 87.36)
    assert V.trail(lv, 0, 102.0, 96.0, 87.36, 1, 5.0) == (1, 96.0)            # 1st level closed beyond: break-even
    nb, s = V.trail(lv, 1, 104.5, 96.0, 96.0, 1, 5.0)
    assert nb == 2 and np.isclose(s, 101.75 - 0.5)                            # 2nd: 0.1 AD under level 1
    assert V.trail(lv, 2, 99.0, 96.0, s, 1, 5.0) == (2, s)                     # never back


def test_shadow_busy_like_the_research():
    sh = dict(s=1, e=100.0, st=98.0, t1=None, take=110.0, part=False, t0=0, q=0)
    assert not V.shadow_step(sh, 101, 99) and V.shadow_step(sh, 101, 97.9)
    u = treug.Live(Store(':memory:'), Settings())
    u.shadow[SYM] = dict(s=1, e=100.0, st=90.0, t1=None, take=200.0, part=False, t0=0, q=0)
    for k in range(864):
        u.shade(SYM, u.shadow[SYM], k * 300, 101, 99)
    assert SYM in u.shadow and u.shadow[SYM]['timed']                         # busy up to the open of bar 864
    u.shade(SYM, u.shadow[SYM], 864 * 300, 101, 99)
    assert SYM not in u.shadow


# ---------------------------------------------------------------------- engine: paper and real
def make(armed=False, strategy='treug', strategies=None, now=1_790_007_200):
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    u = treug.Live(store, s)
    entered, withdrawn = [], []

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return False

    async def withdraw_limits(only=None, quiet=False):
        withdrawn.append(only)
        return 0
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy, strategies=strategies or []),
                           free_slots=lambda: 1, state=dict(positions={}, intents={}), enter=enter, error=lambda exc: None,
                           save=lambda: None, withdraw_limits=withdraw_limits)
    quotes = {SYM: dict(bid=97.4, ask=97.42, t=now)}
    eng = SimpleNamespace(settings=s, paper=paper, treug=u, real=real, errors={}, store=store, universe=[SYM],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: now), rings={})
    for name in ('treug_withdraw', 'treug_place', 'treug_watch', 'treug_15', 'treug_mine', 'treug_coin'):
        setattr(eng, name, getattr(Engine, name).__get__(eng))
    return s, eng, paper, u, entered, withdrawn


def watch_at_limit(now):
    r = rec(tn=now - 3 * 3600)
    w = V.Watch(r); t = r['tn']
    w.step(t, 100, 95.9, 96.2)
    return w, t


def test_place_paper_limit_stop_take_timer_and_no_real_unless_ticked():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(armed=True, strategy='auto', now=now)
    w, t = watch_at_limit(now)
    u.watches[SYM] = [w]
    asyncio.run(Engine.treug_watch(eng, SYM, w, now - 900, 97.6, 96.6, 97.4, now))
    p = paper.positions['T6'][SYM]
    d = p['decision']
    assert p['pending'] and p['limit'] == 96.0 and np.isclose(p['stop'], 96.0 * 0.91) and p['stop_pct'] == 9.0
    assert d['strategy'] == 'treug' and d['version'] == 'v61' and d['hold_min'] == 4320 and np.isclose(d['fixed_take_pct'], (110 / 96 - 1) * 100, atol=1e-3)
    assert d['lv'] == [101.75, 104.25] and d['line'] == w.rec['ln'] and d['wid'] == f"{SYM}:{w.rec['t']}"
    assert p['expires'] == now + int(w.until() - now)
    assert entered == []                                     # «Авто» does not take it (treug_in_auto False)


def test_real_limit_without_stop_timer_or_trailing_when_ticked():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(armed=True, strategy='some', strategies=['treug'], now=now)
    eng.treug = u
    w, t = watch_at_limit(now)
    asyncio.run(Engine.treug_watch(eng, SYM, w, now - 900, 97.6, 96.6, 97.4, now))
    assert len(entered) == 1
    sym, side, stop_pct, d = entered[0]
    assert side == 'LONG' and d['limit_price'] == 96.0 and d['stop_before_liq'] and d['owner_stop']
    assert d['hold_min'] is None and d['lv'] is None and d['t1'] is None


def test_fill_seen_then_trailing_and_drop_withdraws():
    now = 1_790_007_200
    s, eng, paper, u, entered, withdrawn = make(now=now)
    w, t = watch_at_limit(now)
    u.watches[SYM] = [w]
    asyncio.run(Engine.treug_watch(eng, SYM, w, now - 900, 97.6, 96.6, 97.4, now))
    p = paper.positions['T6'][SYM]
    paper.pending('T6', SYM, p, 95.99, 96.0, now + 5)       # the price came back to U: filled
    assert not p['pending']
    asyncio.run(Engine.treug_15(eng, SYM, now, 102.3, 96.5, 102.1, now + 900))
    assert w.phase == 'fill' and SYM not in u.watches
    assert p['stop'] == 96.0 and p['be_on'] and p['nb'] == 1                # level 101.75 closed beyond: break-even
    # a second watch at the limit is dropped by the break: its limit goes
    paper.positions['T6'].pop(SYM)
    w2, t2 = watch_at_limit(now)
    asyncio.run(Engine.treug_watch(eng, SYM, w2, now - 900, 97.6, 96.6, 97.4, now))
    assert paper.positions['T6'][SYM]['pending']
    asyncio.run(Engine.treug_watch(eng, SYM, w2, now, 97.0, 94.0, 95.0, now + 900))   # no fill on paper, U broken
    assert SYM not in paper.positions['T6'] and w2.phase == 'drop'


def test_real_rules_and_auto():
    s = Settings()
    eng = SimpleNamespace(settings=s, treug=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'treug' in engine_mod.real_rules(eng)
    assert not engine_mod.real_follows(eng, 'treug')
    eng.real.limits = RealSettings(strategy='some', strategies=['treug'])
    assert engine_mod.real_follows(eng, 'treug')


def test_live_hour_plan_and_g66_fill_makes_a_watch(monkeypatch, tmp_path):
    s = Settings()
    u = treug.Live(Store(tmp_path / 'v.sqlite'), s)
    hours = 24 * 40
    T = (1_790_000_000 // 3600 * 3600) + 3600 * np.arange(hours)
    rows = [[int(t * 1000), '100', '103', '97', '100', '0', int((t + 3600) * 1000 - 1), '6000000'] for t in T]
    u.put(SYM, rows, now=float(T[-1] + 3600))
    assert len(u.hours[SYM]['T']) == hours and np.isclose(u.turnover(SYM), 24 * 6e6)

    def plan(T_, H, L, C_, n, a, LV, Z, st):
        return dict(s=1, lim=100.0, tgt=110.0, stv=0.3, key=(1, int(T_[n - 60])), ex=dict(hgt=1.0), Lv=100.0,
                    line=[int(T_[n - 60]), 104.0, -1e-5], a0=int(T_[n - 60]))
    monkeypatch.setattr(treug.CORE, 'plan', plan)
    monkeypatch.setattr(treug.CORE, 'context', lambda *a: ([103.0], [(96.0, 96.5, 3), (101.5, 102.0, 4)]))
    o, why = u.hour(SYM, int(T[-1]), busy=False)
    assert why == 'лимитка g66' and o['start'] == T[-1] + 3600
    assert u.hour(SYM, int(T[-1]), busy=True)[1].startswith('треугольник g66')
    u.orders[SYM] = o
    q = dict(h=np.full(300, 100.5), l=np.full(300, 100.2), q=np.ones(300))
    assert u.five(SYM, o['start'], 100.6, 100.3, q) is None and SYM in u.orders        # not touched yet
    w = u.five(SYM, o['start'] + 300, 100.4, 99.9, q)
    assert w is not None and w.U == 96.0 and SYM in u.shadow and SYM not in u.orders
    assert (1, o['key'][1]) in u.mem[SYM]['tdone']
    u.save()
    u2 = treug.Live(u.store, s)
    assert u2.watches[SYM][0].U == 96.0 and SYM in u2.shadow and u2.active(SYM)
