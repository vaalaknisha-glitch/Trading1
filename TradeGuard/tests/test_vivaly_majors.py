"""Owner 5.11 16:08 PC «Шпильки на крупных монетах» (krupnye.py): on a fixed list of 10 large coins a LONG limit -4 % below the
last minute once the bid fell 2 %, take +4 % of the fill, exit 60 min after the fill, no stop of the rule (only the
emergency stop just before the liquidation). Paper M (100 USDT, 10x, 1 trade) and real alike."""
import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import engine as engine_mod, krupnye, ladder, real as real_mod
from backend.vivaly.config import Settings, liquidation_distance
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'XRPUSDT'


def test_settings_account_and_emergency_stop():
    s = Settings()
    assert s.majors_on() and len(s.majors_coins) == 10 and 'BTCUSDT' in s.majors_coins and 'AVAXUSDT' in s.majors_coins
    assert (s.majors_trigger_pct, s.majors_depth_pct, s.majors_take_pct, s.majors_hold_min, s.majors_cooldown_min) == \
        (2.0, 4.0, 4.0, 60, 60)
    a = s.majors_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('M', 100.0, 10, 1)
    assert s.majors_stop_pct(1) == 90.0                                   # 1x: in effect no stop
    st = s.majors_stop_pct(10)
    assert 8.0 < st < liquidation_distance(10, s.maintenance_margin) * 100
    assert s.majors_stop_pct(10, 0.01) < st                               # real: the coin's own maintenance rate
    assert 'M' in Paper(Store(':memory:'), s).accounts
    assert 'M' not in Paper(Store(':memory:'), Settings(majors=False)).accounts
    assert RealSettings(strategy='majors').strategy == 'majors'


def test_trigger_once_per_minute_floor_cooldown_and_only_its_coins():
    s = Settings()
    live = krupnye.Live(Store(':memory:'), s)
    live.minute('ZZZUSDT', 600, 100.0)                                    # not in the list
    assert live.quote('ZZZUSDT', 90.0, 665) is None and 'ZZZUSDT' not in live.ref
    live.minute(SYM, 600, 100.0)
    assert live.quote(SYM, 98.5, 665) is None                             # -1.5 %: nothing
    g = live.quote(SYM, 97.9, 665)                                        # -2.1 %: the order goes out
    assert g and np.isclose(g['level'], 96.0) and np.isclose(g['limit_s'], 600 + 120 + 2 - 665)
    assert live.quote(SYM, 97.0, 670) is None                             # once per reference minute
    live.minute(SYM, 660, 98.0)
    assert live.quote(SYM, 96.0, 725, busy=True) is None                  # a trade of M on the coin
    live.minute(SYM, 720, 98.0)
    assert live.quote(SYM, 96.0, 785) is not None
    live.floors['BTCUSDT'] = 0.99                                         # the order would be below the price floor
    live.minute('BTCUSDT', 600, 100.0)
    assert live.quote('BTCUSDT', 97.9, 665) is None and live.stats[time.strftime('%Y-%m-%d', time.localtime(665))]['floor'] == 1
    live.floors['ETHUSDT'] = 0.97                                         # 0.97 of the price after the 2 % drop: -4 % fits
    live.minute('ETHUSDT', 600, 100.0)
    assert live.quote('ETHUSDT', 97.9, 665) is not None
    live.fill('ADAUSDT', 700)
    live.minute('ADAUSDT', 720, 100.0)
    assert live.quote('ADAUSDT', 97.0, 785) is None                       # cooldown after a fill
    live.minute('ADAUSDT', 700 + 3600, 100.0)
    assert live.quote('ADAUSDT', 97.0, 700 + 3600 + 65) is not None
    live.minute('LTCUSDT', 600, 100.0)
    assert live.quote('LTCUSDT', 90.0, 600 + 60 + 120) is None            # stale reference


def make_engine(s, store, paper, live, quotes, armed=False, strategy='majors', entered=None, intents=None):
    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return False                                                      # a resting limit: not filled yet
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1,
                           state=dict(positions={}, intents=intents if intents is not None else {}), enter=enter,
                           error=lambda e: None)
    eng = SimpleNamespace(settings=s, paper=paper, majors=live, wick=None, ladder=None, pump=None, cascade=None, premium=None,
                          real=real, errors={}, model=None, store=store, universe=[],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes[SYM]['t']), rings={})
    return eng


def placed(s=None):
    s = s or Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = krupnye.Live(store, s)
    live.minute(SYM, 600, 100.0)
    quotes = {SYM: dict(bid=97.9, ask=97.95, t=665)}
    return s, store, paper, live, quotes


def test_paper_m_waits_at_the_limit_then_takes_4_percent():
    s, store, paper, live, quotes = placed()
    eng = make_engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_majors(eng, live.quote(SYM, 97.9, 665), 665))
    p = paper.positions['M'][SYM]
    assert p['pending'] and np.isclose(p['limit'], 96.0) and p['side'] == 'LONG' and not eng.errors
    assert np.isclose(p['take_pct'], 4.0) and np.isclose(p['stop_pct'], s.majors_stop_pct(10)) and p['leverage'] == 10
    assert np.isclose(p['margin'], 100.0)
    d = p['decision']
    assert d['strategy'] == 'majors' and d['hold_min'] == 60 and d['fixed_take_pct'] == 4.0 and d['stop_before_liq']
    assert paper.can_open('M', 'ADAUSDT', 5, 666) == 'max positions'      # one trade at a time (owner 5.11)
    assert paper.tick(SYM, 97.0, 97.1, 670) == [] and paper.positions['M'][SYM]['pending']
    paper.tick(SYM, 95.9, 96.0, 680)                                      # the drop pierces the order
    p = paper.positions['M'][SYM]
    assert not p['pending'] and p['entry'] == 96.0 and p['opened'] == 680
    assert np.isclose(p['stop'], 96.0 * (1 - s.majors_stop_pct(10) / 100))
    Engine.quote_majors(eng, SYM, 95.9, 681)                              # the fill starts the cooldown
    assert live.filled[SYM] == 680
    closed = paper.tick(SYM, 99.9, 100.0, 900)                            # +4 % passed: the resting take filled
    assert closed and closed[0]['reason'] == 'TAKE' and np.isclose(closed[0]['exit'], 96.0 * 1.04)
    assert closed[0]['pnl'] > 0


def test_paper_m_emergency_stop_before_liquidation():
    s, store, paper, live, quotes = placed()
    eng = make_engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_majors(eng, live.quote(SYM, 97.9, 665), 665))
    paper.tick(SYM, 95.9, 96.0, 680)
    stop = paper.positions['M'][SYM]['stop']
    closed = paper.tick(SYM, stop * 0.999, stop, 700)                     # the crash goes on: closed before liquidation
    assert closed and closed[0]['reason'] != 'LIQUIDATION' and closed[0]['pnl'] < -80   # ~-88 % of the 100 USDT margin


def test_a_missed_order_expires_and_frees_the_slot():
    s, store, paper, live, quotes = placed()
    eng = make_engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_majors(eng, live.quote(SYM, 97.9, 665), 665))
    paper.tick(SYM, 97.5, 97.6, 723)
    assert SYM not in paper.positions['M'] and paper.can_open('M', 'ADAUSDT', 5, 724) is None


def test_majors_trade_closes_on_its_timer_from_the_fill():
    s, store, paper, live, quotes = placed()
    eng = make_engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_majors(eng, live.quote(SYM, 97.9, 665), 665))
    paper.tick(SYM, 95.9, 96.0, 680)
    paper.since = lambda account: None          # the test's clock starts at 0, before the plan's fresh start
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    quotes[SYM].update(bid=97.0, ask=97.05, t=680 + (s.majors_hold_min - 1) * 60)
    asyncio.run(Engine.exits(eng, quotes[SYM]['t']))
    assert SYM in paper.positions['M']                                    # the timer counts from the fill
    quotes[SYM]['t'] = 680 + s.majors_hold_min * 60 + 5
    asyncio.run(Engine.exits(eng, quotes[SYM]['t']))
    assert SYM not in paper.positions['M']


def test_fixed_take_whatever_the_stop():
    s = Settings()
    for stop in (8.8, 30.0, 90.0):
        p = dict(side='LONG', entry=96.0, stop_pct=stop, decision=dict(target='scalp15', strategy='majors', fixed_take_pct=4.0))
        ladder.setup(p, s)
        assert np.isclose(p['take_pct'], 4.0) and not p['ladder']


def test_real_follows_majors_and_auto():
    s, store, paper, live, quotes = placed()
    entered = []
    eng = make_engine(s, store, paper, live, quotes, armed=True, strategy='auto', entered=entered)
    assert 'majors' in engine_mod.real_rules(eng)
    asyncio.run(Engine.enter_majors(eng, live.quote(SYM, 97.9, 665), 665))
    ((sym, side, stop_pct, decision),) = entered
    assert sym == SYM and side == 'LONG' and decision['strategy'] == 'majors' and np.isclose(decision['limit_price'], 96.0)
    for st, want in (('majors', True), ('wick', False)):
        e2 = make_engine(s, store, paper, live, quotes, armed=True, strategy=st, entered=[])
        e2.wick = object()
        assert engine_mod.real_follows(e2, 'majors') is want
    e3 = make_engine(Settings(majors_in_auto=False), store, paper, live, quotes, armed=True, strategy='auto', entered=[])
    assert not engine_mod.real_follows(e3, 'majors')


def test_feed_watches_the_majors_outside_the_list():
    s = Settings()
    eng = SimpleNamespace(settings=s, majors=object())
    assert Engine.extra_coins(eng) == s.majors_coins
    eng.majors = None
    assert Engine.extra_coins(eng) == []


# ---------------------------------------------------------------------- real on a fake Binance
@pytest.fixture
def fake_real(tmp_path, monkeypatch):
    from test_vivaly_real import Fake
    fake = Fake()
    monkeypatch.setattr(real_mod, 'Client', lambda key, secret: fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: False)
    monkeypatch.setattr(real_mod.keystore, 'available', lambda: False)
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    return r, fake


def test_real_majors_limit_emergency_stop_and_take(fake_real):
    r, fake = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=10, active_bots=1, strategy='majors'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='majors', t=time.time(), hold_min=60, fixed_take_pct=4.0, take_pct=4.0,
                   limit_price=96.0, limit_s=60, stop_before_liq=True, stop_pct=8.8)
        assert not await r.enter('ABCUSDT', 'LONG', 8.8, dec)            # a resting limit, not filled yet
        ((cid, it),) = r.state['intents'].items()
        o = fake.orders[cid]['params']
        assert (float(o['price']), o['timeInForce'], o['side']) == (96.0, 'GTX', 'BUY')
        assert abs(it['ctx']['stop_pct'] - r.settings.majors_stop_pct(10, 0.01)) < 1e-9     # this coin's liquidation
        fake.fill_limit(cid)
        await r.watchers[cid]
        p = r.state['positions']['ABCUSDT']
        assert p['entry'] == 96.0 and np.isclose(p['take_pct'], 4.0)
        assert abs(p['stop'] - 96.0 * (1 - it['ctx']['stop_pct'] / 100)) < 1e-9
        takes = [x['params'] for x in fake.orders.values() if x['params'].get('side') == 'SELL']
        assert takes and abs(float(takes[0]['price']) - 99.84) < 0.011                    # the resting take +4 %
    asyncio.run(go())
