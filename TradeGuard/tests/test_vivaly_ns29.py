"""Owner 27.11.2026 02:14 PC «Нейросеть НС-29» (ns29.py + engine.ns29_cycle): signals of the PC service -> market entry on
paper NS29 and (ticked + armed) real; stop k x ATR(1h) <= 9 % never beyond the liquidation, take 2 stops, 48 h."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.vivaly import config, engine as engine_mod, ns29 as N, real
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

# owner 27.11 11:22 PC: «Нейросеть НС-29» conserved (config.CONSERVED) — its code is checked as if it ran (conftest)
NOW = 1_795_600_000.0
T = int(NOW // 900 * 900)


def row(coin='ABC', side=-1, k=3, ex=1, bv=4.2, passed=True, stop=4.5, price=100.0):
    a = [(sd, kk, e) for sd in (1, -1) for kk in (1, 2, 3) for e in (1, 2, 3)].index((side, k, ex))
    return dict(sym=coin + 'USDT', coin=coin, act=a, side=side, k=k, exit=ex, bv=bv, passed=passed, price=price,
                atr1h=price * stop / 100 / k, stop_pct=stop, take_pct=2 * stop, pred=[0.0] * 18)


def write(tmp_path, rows, t=T, made=None):
    p = tmp_path / 'signals.json'
    p.write_text(json.dumps(dict(T=t, made=made or t + 40, version='ns29-1', model='НС-29', thr=3.51, coins=30,
                                 syms=sorted({r['sym'] for r in rows}), rows=rows, errors={}, signals=len(rows), sec=20)),
                 encoding='utf-8')
    return p


def test_account_and_real_list():
    s = Settings()
    assert s.ns29_on() and 'ns29' not in config.CONSERVED
    a = s.ns29_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('NS29', 100.0, 10, 30)
    assert 'NS29' in Paper(Store(':memory:'), s).accounts
    assert 'ns29' in config.REAL_ACTIVE and real.real_allowed(dict(strategy='ns29'))
    assert RealSettings(strategy='ns29').strategy == 'ns29'
    assert RealSettings(strategy='some', strategies=['ns29']).strategies == ['ns29']
    assert s.ns29_skip == ['TON']


def test_real_takes_it_only_when_ticked():
    eng = engine_mod.Engine.__new__(engine_mod.Engine)
    eng.settings = Settings()
    eng.ns29 = object()
    assert 'ns29' in engine_mod.real_rules(eng)
    for st, picked, want in (('auto', [], False), ('some', ['ns29'], True), ('ns29', [], True), ('some', [], False)):
        eng.real = SimpleNamespace(limits=SimpleNamespace(strategy=st, strategies=picked))
        assert engine_mod.real_follows(eng, 'ns29') is want, st


def test_todo_only_passing_e1_and_not_skipped(tmp_path):
    rows = [row('ABC', bv=4.0), row('XYZ', side=1, bv=5.0), row('TON', bv=9.0), row('EEE', ex=2, bv=8.0),
            row('LOW', bv=1.0, passed=False)]
    L = N.Live(None, Settings(), path=write(tmp_path, rows))
    assert L.read(T + 60)
    assert [r['coin'] for r in L.todo()] == ['XYZ', 'ABC']
    assert not L.read(T + 61)                                    # the same file / boundary is traded once


def test_late_file_is_not_traded(tmp_path):
    L = N.Live(None, Settings(), path=write(tmp_path, [row()]))
    assert not L.read(T + N.FRESH_S + 5)


def test_decision():
    d = N.decision(row(stop=4.5), NOW, T)
    assert d['strategy'] == 'ns29' and d['market'] and d['target'] == 'scalp15' and d['hold_min'] == 2880
    assert d['stop_pct'] == 4.5 and d['fixed_take_pct'] == 9.0 == d['take_pct'] and d['stop_cap_liq']


def engine(tmp_path, rows, armed=False, strategy='auto', picked=()):
    s = Settings(ns29_autostart=False)
    eng = engine_mod.Engine.__new__(engine_mod.Engine)
    eng.settings, eng.store, eng.errors = s, Store(tmp_path / 'v.sqlite'), {}
    eng.paper = Paper(eng.store, s)
    eng.ns29 = N.Live(eng.store, s, path=write(tmp_path, rows))
    eng.feed = SimpleNamespace(quotes={r['sym']: dict(bid=100.0, ask=100.01, t=NOW) for r in rows})
    entered = []

    async def enter(sym, side, stop, dec):
        entered.append((sym, side, stop, dec))
        return True
    eng.real = SimpleNamespace(armed=armed, limits=SimpleNamespace(strategy=strategy, strategies=list(picked)),
                               free_slots=lambda: 5, state={'positions': {}, 'intents': {}}, enter=enter, error=lambda e: None)
    assert eng.ns29.read(NOW)
    return eng, entered


def test_cycle_paper_stop_take_and_real_tick(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'PAUSE', tmp_path / 'no_pause.flag')
    rows = [row('ABC', side=-1, stop=4.5), row('BIG', side=1, stop=9.0)]
    eng, entered = engine(tmp_path, rows, armed=True, strategy='some', picked=['ns29'])
    asyncio.run(eng.ns29_cycle(NOW))
    a, b = eng.paper.positions['NS29']['ABCUSDT'], eng.paper.positions['NS29']['BIGUSDT']
    assert a['side'] == 'SHORT' and abs(a['stop_pct'] - 4.5) < 1e-9 and a['decision']['fixed_take_pct'] == 9.0
    cap = eng.settings.ladder_stop_pct(10)
    assert b['side'] == 'LONG' and abs(b['stop_pct'] - min(9.0, cap)) < 1e-9 < cap   # 9 % at 10x: just before the liquidation
    assert b['decision']['fixed_take_pct'] == 18.0                                   # the take stays 2 stops of the net
    assert [(x[0], x[1], x[2]) for x in entered] == [('ABCUSDT', 'SHORT', 4.5), ('BIGUSDT', 'LONG', 9.0)]
    assert all(x[3]['strategy'] == 'ns29' and x[3]['stop_cap_liq'] for x in entered)  # real caps at ITS leverage itself


def test_cycle_real_not_in_auto_and_one_trade_per_coin(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'PAUSE', tmp_path / 'no_pause.flag')
    eng, entered = engine(tmp_path, [row('ABC')], armed=True, strategy='auto')
    asyncio.run(eng.ns29_cycle(NOW))
    assert 'ABCUSDT' in eng.paper.positions['NS29'] and not entered
    first = eng.paper.positions['NS29']['ABCUSDT']['opened']
    asyncio.run(eng.ns29_cycle(NOW + 900))
    assert eng.paper.positions['NS29']['ABCUSDT']['opened'] == first


def test_take_closes_on_paper_and_48h_timer(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'PAUSE', tmp_path / 'no_pause.flag')
    eng, _ = engine(tmp_path, [row('ABC', side=1, stop=2.0)])
    asyncio.run(eng.ns29_cycle(NOW))
    p = eng.paper.positions['NS29']['ABCUSDT']
    take = p['entry'] * 1.04
    closed = eng.paper.tick('ABCUSDT', take * 1.001, take * 1.0012, NOW + 60)
    assert closed and closed[0]['reason'] == 'TAKE'


def test_service_script_is_in_the_repo():
    from pathlib import Path
    s = Settings()
    assert s.ns29_script.endswith(r'TradeGuard\scripts\ns29_live.py')
    assert (Path(__file__).parent.parent / 'scripts' / 'ns29_live.py').exists()
