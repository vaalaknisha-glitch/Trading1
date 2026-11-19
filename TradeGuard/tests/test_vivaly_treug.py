"""Owner 19.11.2026 03:13 PC «Треугольник v35 / p72» (treug_p72.py = the research program verbatim, treug.py, engine
minute_treug / treug_bar / treug_place / treug_exit): paper TR = the program's limit, stop, half at the first target +
break-even, take, 72 h; real = the entry and the take only, no stop of the strategy (only the emergency stop before the
liquidation), no timer, no half."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import config, engine as engine_mod, real as real_mod, treug, treug_p72
from backend.vivaly.bars import C, COLS
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'
HERE = Path(__file__).parent
# the research 5-minute files (07.2025-10.2026), on the PC and in the project files; the check is skipped without them
DIRS = [os.environ.get('TREUG_5M_DIR', ''), r'E:\VivaBook\research\figury_programma\new5m', '/mnt/project-files/figury_programma/new5m']


def _data(coin):
    for d in DIRS:
        p = Path(d) / f'new_{coin}_202507_202610.npy' if d else None
        if p and p.exists():
            return np.load(p)
    return None


@pytest.mark.parametrize('coin', ['ADA', 'SOL'])
def test_core_gives_the_research_programs_trades(coin):
    """prog35.run(..., ['p72:...']) on the same file gave these trades (tests/fixtures_treug, 19.11): every entry, stop, first target,
    take and result must be the same with the bot's copy of the code."""
    B = _data(coin)
    if B is None:
        pytest.skip('no research 5m file here')
    want = json.loads((HERE / 'fixtures_treug' / f'treug_p72_{coin}.json').read_text())
    got = treug_p72.replay(B)
    assert len(got) == len(want)
    for a, b in zip(want, got):
        assert a['t'] == b['t'] and a['side'] == b['side'] and a['why'] == b['why']
        for k in ('entry', 'stop', 'take', 'p'):
            assert np.isclose(a[k], b[k], rtol=0, atol=1e-12)
        assert (a['t1'] is None) == (b['t1'] is None) and (a['t1'] is None or np.isclose(a['t1'], b['t1'], rtol=0, atol=1e-12))


def test_settings_account_and_core_version():
    s = Settings()
    assert s.treug and s.treug_on() and not s.treug_in_auto and s.treug_hold_min == 72 * 60
    assert s.treug_min_turnover_usdt == 48e6
    a = s.treug_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('TR', 100.0, 10, 5)
    assert treug_p72.VERSION == 'v35 / p72' and treug_p72.FIXES == (37, 43, 47, 50, 56, 57, 59, 62, 64, 68, 69, 70, 71, 72)
    assert RealSettings(strategy='treug').strategy == 'treug'
    assert RealSettings(strategy='some', strategies=['treug']).strategies == ['treug']


def test_levels_of_first_target_and_take():
    o = dict(s=1, lim=100.0, stv=0.4, tgt=110.0)
    lv = treug_p72.levels_of(o, LV=[100.8, 103.0], Z=[(104.0, 104.5, 3)], a=5.0)
    assert lv['entry'] == 100.0 and np.isclose(lv['stop'], 98.0) and lv['take'] == 110.0
    assert np.isclose(lv['t1'], 103.0 - 0.25)            # 100.8 is nearer than 0.2 AD (1.0): the next level, 0.05 AD before
    short = treug_p72.levels_of(dict(s=-1, lim=100.0, stv=0.3, tgt=90.0), LV=[], Z=[], a=5.0)
    assert np.isclose(short['stop'], 101.5) and short['t1'] is None


def test_fast_check_run_and_volume():
    h = np.full(300, 101.0); l = np.full(300, 100.5); q = np.ones(300)
    assert not treug_p72.fast(h, l, q, 300, 100.0, 1, 5.0)
    h2 = h.copy(); h2[-5] = 104.0                         # the last hour ran 4 = 0.8 AD down to the limit
    assert treug_p72.fast(h2, l, q, 300, 100.0, 1, 5.0)
    q2 = q.copy(); q2[-3:] = 4.0                          # the last 15 minutes 4x the usual volume
    assert treug_p72.fast(h, l, q2, 300, 100.0, 1, 5.0)


def test_live_hour_and_memory(monkeypatch, tmp_path):
    s = Settings()
    u = treug.Live(Store(tmp_path / 'v.sqlite'), s)
    hours = 24 * 40
    T = (1_790_000_000 // 3600 * 3600) + 3600 * np.arange(hours)
    rows = [[int(t * 1000), '1', '1.1', '0.9', '1', '0', int((t + 3600) * 1000 - 1), '6000000'] for t in T]
    u.put(SYM, rows, now=float(T[-1] + 3600))
    assert len(u.hours[SYM]['T']) == hours and np.isclose(u.turnover(SYM), 24 * 6e6)
    calls = []

    def plan(T_, H, L, C_, n, a, LV, Z, st):
        calls.append(n)
        return dict(s=1, lim=0.95, tgt=1.3, stv=0.35, key=(1, int(T_[n - 60])), ex={}, Lv=0.96, line=[int(T_[n - 60]), 1.1, -1e-6],
                    a0=int(T_[n - 60]))
    monkeypatch.setattr(treug.CORE, 'plan', plan)
    monkeypatch.setattr(treug.CORE, 'context', lambda *a: ([1.05, 1.2], []))
    o, why = u.hour(SYM, int(T[-1]), busy=False)
    assert why == 'лимитка' and o['side'] == 'LONG' and o['entry'] == 0.95 and o['take'] == 1.3
    assert np.isclose(o['stop'], 0.95 - 0.35 * o['a']) and o['start'] == T[-1] + 3600 and o['end'] == T[-1] + 7200
    assert u.hour(SYM, int(T[-1]), busy=True) == (None, 'сделка по монете открыта') and len(calls) == 1
    assert u.hour(SYM, int(T[-2]), busy=False)[1] == 'нет свечи часа'
    u.filled(SYM, o['key'])
    u.save()
    u2 = treug.Live(u.store, s)
    assert tuple(o['key']) in u2.mem[SYM]['tdone']
    u2.dead(SYM, o['key'])
    assert tuple(o['key']) not in u2.mem[SYM]['tdone']


# ---------------------------------------------------------------------- engine: the limit, fix 57, paper and real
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
    quotes = {SYM: dict(bid=100.5, ask=100.52, t=now)}
    eng = SimpleNamespace(settings=s, paper=paper, treug=u, real=real, errors={}, store=store, universe=[SYM],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: now), rings={})
    for name in ('treug_withdraw', 'treug_bar', 'treug_place', 'treug_exit', 'treug_coin'):
        setattr(eng, name, getattr(Engine, name).__get__(eng))
    return s, eng, paper, u, entered, withdrawn


def ring_with(end, high=100.8, low=100.3, qv=1000.0, last=None):
    """A ring of minutes up to `end` (exclusive): flat bars; `last` = (high, low) of the last 5-minute bar."""
    tt = np.arange(end - 2 * 86400, end, 60, dtype=np.int64)
    xx = np.full((len(tt), len(COLS)), np.nan)
    xx[:, C['high']] = high; xx[:, C['low']] = low; xx[:, C['quote_volume']] = qv; xx[:, C['close']] = (high + low) / 2
    if last is not None:
        xx[-5:, C['high']], xx[-5:, C['low']] = last
    return SimpleNamespace(n=len(tt), peek=lambda: (tt, xx))


def order(end):
    return dict(symbol=SYM, s=1, side='LONG', lim=100.0, entry=100.0, stop=98.0, t1=103.0, take=106.0, a=5.0, Lv=100.2,
                line=[end - 100 * 3600, 108.0, -2e-5], a0=end - 100 * 3600, key=[1, end - 100 * 3600], hour_t=end - 3600,
                start=end, end=end + 3600, state='new', ex=dict(nt=3, dur=100, hgt=1.6))


def test_hour_start_places_the_paper_limit_and_real_entry_and_take_only():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(armed=True, now=now)
    eng.rings[SYM] = ring_with(now)
    u.orders[SYM] = order(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    p = paper.positions['TR'][SYM]
    assert p['pending'] and p['limit'] == 100.0 and np.isclose(p['stop'], 98.0) and p['expires'] == now + 3600
    d = p['decision']
    assert d['strategy'] == 'treug' and d['t1'] == 103.0 and d['take_v'] == 106.0 and np.isclose(d['fixed_take_pct'], 6.0)
    assert d['hold_min'] == 4320 and d['line'] and d['lv'] == 100.2
    assert len(entered) == 1
    sym, side, stop_pct, rd = entered[0]
    # owner 19.11: real = the entry and the take only — the emergency stop before the liquidation, no timer, no half
    assert rd['stop_before_liq'] and rd['owner_stop'] and rd['t1'] is None and rd['hold_min'] is None
    assert rd['limit_price'] == 100.0 and np.isclose(rd['fixed_take_pct'], 6.0) and rd['limit_s'] == 3600
    # the paper limit fills like a resting limit
    paper.tick(SYM, 99.99, 100.0, now + 10)
    assert not paper.positions['TR'][SYM].get('pending')
    asyncio.run(Engine.treug_bar(eng, SYM, now + 300, now + 300))
    assert SYM not in u.orders and (1, now - 100 * 3600) in u.mem[SYM]['tdone']


def test_real_not_without_tick():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(armed=True, strategy='auto', now=now)
    eng.rings[SYM] = ring_with(now)
    u.orders[SYM] = order(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    assert SYM in paper.positions['TR'] and entered == []          # «Авто» does not take it (treug_in_auto False)


def test_fast_bar_withdraws_and_a_touch_in_it_ends_the_order():
    now = 1_790_007_200
    s, eng, paper, u, entered, withdrawn = make(now=now)
    eng.rings[SYM] = ring_with(now, high=104.0)                     # the last hour ran 4 = 0.8 AD down towards the limit
    u.orders[SYM] = order(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    assert SYM not in paper.positions['TR'] and u.orders[SYM]['state'] == 'fast'
    u.mem[SYM] = dict(tdone={(1, now - 100 * 3600)})
    eng.rings[SYM] = ring_with(now + 300, high=104.0, last=(100.4, 99.9))     # the fast bar touched the limit
    asyncio.run(Engine.treug_bar(eng, SYM, now + 300, now + 300))
    assert SYM not in u.orders and (1, now - 100 * 3600) not in u.mem[SYM]['tdone']


def test_fast_bar_without_touch_then_calm_bar_places_again():
    now = 1_790_007_200
    s, eng, paper, u, entered, withdrawn = make(now=now)
    u.orders[SYM] = order(now)
    eng.rings[SYM] = ring_with(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    assert paper.positions['TR'][SYM]['pending']
    eng.rings[SYM] = ring_with(now + 300, qv=1000.0, last=(100.8, 100.3))
    xx = eng.rings[SYM].peek()[1]
    xx[-15:, C['quote_volume']] = 5000.0                            # 15 minutes of 5x volume: the next bar is «fast»
    asyncio.run(Engine.treug_bar(eng, SYM, now + 300, now + 300))
    assert SYM not in paper.positions['TR'] and u.orders[SYM]['state'] == 'fast'
    eng.rings[SYM] = ring_with(now + 600)                           # calm again, no touch in the fast bar
    eng.feed.quotes[SYM] = dict(bid=100.5, ask=100.52, t=now + 600)
    asyncio.run(Engine.treug_bar(eng, SYM, now + 600, now + 600))
    assert paper.positions['TR'][SYM]['pending'] and u.orders[SYM]['state'] == 'live'
    asyncio.run(Engine.treug_bar(eng, SYM, now + 3600, now + 3600))     # the hour is over: the limit goes
    assert SYM not in u.orders and SYM not in paper.positions['TR']


def test_paper_half_at_first_target_then_break_even_one_trade_row():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(now=now)
    eng.rings[SYM] = ring_with(now)
    u.orders[SYM] = order(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    paper.tick(SYM, 99.99, 100.0, now + 10)
    p = paper.positions['TR'][SYM]
    qty = p['qty']
    paper.tick(SYM, 103.01, 103.03, now + 60)                       # the first target
    assert Engine.treug_exit(eng, 'TR', SYM, p, 1, now + 61) is None
    assert p['t_half'] and np.isclose(p['qty'], qty / 2) and p['stop'] == p['entry'] and p['be_on']
    closed = paper.tick(SYM, 99.99, 100.01, now + 120)              # back to the entry: break-even for the rest
    assert closed and closed[0]['reason'] == 'BREAKEVEN'
    t = closed[0]
    half = 0.5 * qty * 3.0                                          # +3 on half
    fees = 0.5 * qty * 100.0 * s.maker_fee + 0.5 * qty * 103.0 * s.maker_fee + 0.5 * qty * 100.0 * s.maker_fee
    assert t['gross'] > half - 0.5 * qty * 0.1 and np.isclose(t['fees'], fees + t['exit'] * 0.5 * qty * s.taker_fee)
    assert len(paper.store.trades('TR')) == 1


def test_paper_take_and_stop_of_the_program():
    now = 1_790_007_200
    s, eng, paper, u, entered, _ = make(now=now)
    eng.rings[SYM] = ring_with(now)
    u.orders[SYM] = order(now)
    asyncio.run(Engine.treug_bar(eng, SYM, now, now))
    paper.tick(SYM, 99.99, 100.0, now + 10)
    closed = paper.tick(SYM, 97.9, 97.92, now + 30)
    assert closed and closed[0]['reason'] == 'STOP' and np.isclose(closed[0]['exit'], 97.9 * (1 - s.slippage))


def test_coin_needs_the_list_and_48m_turnover(tmp_path):
    s, eng, paper, u, entered, _ = make()
    assert Engine.treug_coin(eng, SYM) == (False, 'мало истории')
    T = 1_790_000_000 // 3600 * 3600 + 3600 * np.arange(24 * 40)
    u.put(SYM, [[int(t * 1000), '1', '1', '1', '1', '0', int((t + 3600) * 1000 - 1), '1000000'] for t in T], float(T[-1] + 3600))
    ok, why = Engine.treug_coin(eng, SYM)
    assert not ok and 'оборот 24 млн' in why
    u.put(SYM, [[int(t * 1000), '1', '1', '1', '1', '0', int((t + 3600) * 1000 - 1), '3000000'] for t in T], float(T[-1] + 3600))
    assert Engine.treug_coin(eng, SYM) == (True, '')
    eng.universe = ['XYZUSDT']
    assert Engine.treug_coin(eng, SYM)[0] is False


def test_real_rules_and_follows():
    s = Settings()
    eng = SimpleNamespace(settings=s, treug=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'treug' in engine_mod.real_rules(eng)
    assert not engine_mod.real_follows(eng, 'treug')                # not in «Авто»
    eng.real.limits = RealSettings(strategy='some', strategies=['treug'])
    assert engine_mod.real_follows(eng, 'treug')


@pytest.mark.clean_panel
def test_real_list_holds_only_treug():
    # owner 19.11 03:13 PC: «Треугольник» may reach real (when ticked and armed by the owner); the old ones still may not
    assert 'treug' not in config.CONSERVED and real_mod.real_allowed(dict(strategy='treug'))
    assert not real_mod.real_allowed(dict(strategy='wick')) and not real_mod.real_allowed({})
