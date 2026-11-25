"""Owner 25.11.2026 «Ложный перелом» (lozhnyj.py + engine.lozhnyj_cycle): signals of the PC service -> paper LP / LP2 only."""
import json
import time
from types import SimpleNamespace

import pytest

from backend.vivaly import config, engine as engine_mod, lozhnyj as LZ, real
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store

NOW = 1_795_600_000.0


def row(sym='ABCUSDT', grp='LP', tr=1, ok=1, e=100.0, u=0.5, t=None, rkE=0.95):
    t = int(NOW // 900 * 900) if t is None else t
    w = tr
    lim = e / (1 + w * u / 100)
    return dict(sym=sym, grp=grp, t=t, tr=w, side='LONG' if w > 0 else 'SHORT', typ='c4', e=e, u_pct=u, lim=lim,
                take=lim * (1 + w * 10 * u / 100), liq=lim * (1 - w * 0.09), until=t + 1800, rkS=0.9, rkR=0.9, rkW=0.9,
                rkL=0.2, rkE=rkE, ok=ok)


def write(tmp_path, rows, t=NOW):
    p = tmp_path / 'signals.json'
    p.write_text(json.dumps(dict(version='lp-1', t=t, bar=int(t // 900 * 900), model=202611, model_ok=True,
                                 coins=sorted({r['sym'] for r in rows}), rows=rows)), encoding='utf-8')
    return p


@pytest.mark.clean_panel
def test_accounts_paper_only():
    s = Settings()
    assert [(a.name, a.margin, a.leverage, a.max_positions) for a in s.lozhnyj_accounts()] == [('LP', 100.0, 10, 10), ('LP2', 100.0, 10, 10)]
    assert 'lozhnyj' not in config.REAL_ACTIVE and not real.real_allowed(dict(strategy='lozhnyj'))
    eng = engine_mod.Engine.__new__(engine_mod.Engine)
    eng.settings = s
    eng.lozhnyj = object()
    assert 'lozhnyj' not in engine_mod.real_rules(eng)
    if s.lozhnyj_on():
        assert {'LP', 'LP2'} <= set(Paper(Store(':memory:'), s).accounts)
    assert not {'LP', 'LP2'} & set(Paper(Store(':memory:'), Settings(lozhnyj=False)).accounts)


def test_decision_limit_take_and_life():
    r = row(tr=-1)
    d = LZ.decision(r, NOW)
    assert d['limit_price'] == r['lim'] and d['fill_through'] == 0.0 and d['hold_min'] == 4320 and d['stop_pct'] == 9.0
    assert abs(d['take_pct'] - 5.0) < 1e-6 and d['limit_s'] == int(r['until'] - NOW)
    assert LZ.decision(dict(r, until=NOW + 5), NOW) is None                  # the limit is (almost) dead


def engine(tmp_path, rows, quotes):
    s = Settings(lozhnyj_autostart=False)
    eng = engine_mod.Engine.__new__(engine_mod.Engine)
    eng.settings, eng.store, eng.errors = s, Store(tmp_path / 'v.sqlite'), {}
    eng.paper = Paper(eng.store, s)
    for a in s.lozhnyj_accounts():
        eng.paper.accounts[a.name] = a
        eng.paper.positions.setdefault(a.name, {})
    eng.lozhnyj = LZ.Live(eng.store, s, path=write(tmp_path, rows))
    eng.feed = SimpleNamespace(quotes=quotes)
    assert eng.lozhnyj.read(NOW)
    return eng


def test_cycle_places_limits_on_lp_and_lp2_once(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'PAUSE', tmp_path / 'no_pause.flag')
    rows = [row('ABCUSDT', 'LP'), row('XYZUSDT', 'LP2', tr=-1), row('NOPUSDT', 'LP', ok=0)]
    q = {s: dict(bid=100.0, ask=100.01, t=NOW) for s in ('ABCUSDT', 'XYZUSDT', 'NOPUSDT')}
    eng = engine(tmp_path, rows, q)
    eng.lozhnyj_cycle(NOW)
    a, b = eng.paper.positions['LP'].get('ABCUSDT'), eng.paper.positions['LP2'].get('XYZUSDT')
    assert a and a['pending'] and abs(a['limit'] - rows[0]['lim']) < 1e-9 and a['side'] == 'LONG'
    assert b and b['pending'] and b['side'] == 'SHORT'
    assert 'NOPUSDT' not in eng.paper.positions['LP']                        # not passing E10L
    eng.paper.positions['LP'].clear()
    eng.lozhnyj_cycle(NOW + 10)
    assert not eng.paper.positions['LP']                                     # a row is handled once


def test_no_quote_waits_and_price_through_limit_enters_at_market(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'PAUSE', tmp_path / 'no_pause.flag')
    r = row('ABCUSDT', 'LP')
    eng = engine(tmp_path, [r], {})
    eng.lozhnyj_cycle(NOW)
    assert not eng.paper.positions['LP']
    eng.feed.quotes['ABCUSDT'] = dict(bid=r['lim'] * 0.998, ask=r['lim'] * 0.999, t=NOW + 5)
    eng.lozhnyj_cycle(NOW + 5)
    p = eng.paper.positions['LP']['ABCUSDT']
    assert not p.get('pending') and p['decision'].get('late')


def test_stale_file_is_not_traded(tmp_path):
    k = LZ.Live(None, Settings(), path=write(tmp_path, [row()], t=NOW - 3600))
    assert not k.read(NOW) and k.error == 'файл сигналов старый'
