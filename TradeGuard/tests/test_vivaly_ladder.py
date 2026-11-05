"""Owner 5.11 «Лесенка Шпилек» (lesenka.py): on the «Шпильки» trigger three resting LONG limits -6/-8/-10 %, the spot filter
of #293 on every rung, coins up 15 % in 24 h skipped, exit at market 60 min after the first fill, no take, no stop of the
rule (only the emergency stop just before the liquidation). Paper Y (100 USDT, 10x, 1 trade) and real alike."""
import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import engine as engine_mod, lesenka, real as real_mod
from backend.vivaly.config import Settings, liquidation_distance
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings
from test_vivaly_wick_spot import make_spot


def test_settings_and_emergency_stop():
    s = Settings()
    assert s.ladder_on() and s.ladder_levels == [6.0, 8.0, 10.0] and s.ladder_hold_min == 60
    a = s.ladder_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('Y', 100.0, 10, 1)
    assert s.ladder_stop_pct(1) == 90.0                                   # 1x: in effect no stop
    st = s.ladder_stop_pct(10)                                            # just before the liquidation (~9.5 %)
    assert 8.0 < st < liquidation_distance(10, s.maintenance_margin) * 100
    assert s.ladder_stop_pct(10, 0.01) < st                               # real: the coin's own maintenance rate
    assert 'Y' in Paper(Store(':memory:'), s).accounts
    assert 'Y' not in Paper(Store(':memory:'), Settings(ladder=False)).accounts


def live(s, store, sp, rise=None):
    lv = lesenka.Live(store, s)
    lv.spot = sp
    lv.rise = rise
    return lv


def spot_at(sp, ref, now_price, t=600):
    sp.trade('XUSDT', t + 55, ref)
    sp.trade('XUSDT', t + 62, now_price)


def test_quote_rungs_and_spot_filter_per_rung():
    s = Settings()
    store = Store(':memory:')
    sp = make_spot(('XUSDT', 'NOSPOTUSDT'))
    lv = live(s, store, sp)
    lv.minute('NOSPOTUSDT', 600, 100.0)
    assert lv.quote('NOSPOTUSDT', 96.9, 665) is None                      # no spot pair
    lv.minute('XUSDT', 600, 100.0)
    spot_at(sp, 10.0, 9.9)                                                # spot -1 %
    assert lv.quote('XUSDT', 97.5, 665) is None                           # not yet -3 %
    g = lv.quote('XUSDT', 96.9, 666)
    assert [r['pct'] for r in g['rungs']] == [6.0, 8.0, 10.0]
    assert [round(r['level'], 6) for r in g['rungs']] == [94.0, 92.0, 90.0] and g['limit_s'] == 600 + 122 - 666
    assert lv.quote('XUSDT', 96.0, 667) is None                           # one ladder per reference minute
    lv.minute('XUSDT', 660, 100.0)
    spot_at(sp, 10.0, 9.5, t=660)                                         # spot -5 %: the -6 % rung (limit 4 %) goes away
    g = lv.quote('XUSDT', 96.9, 725)
    assert [r['pct'] for r in g['rungs']] == [8.0, 10.0] and g['vetoed'] == [6.0]
    lv.minute('XUSDT', 720, 100.0)
    spot_at(sp, 10.0, 9.1, t=720)                                         # spot -9 %: every rung
    assert lv.quote('XUSDT', 96.9, 785) is None
    assert sum(d.get('skipped', 0) for d in lv.stats.values()) == 1 + 3


def test_coin_up_15_percent_in_a_day_is_skipped():
    s = Settings()
    sp = make_spot()
    lv = live(s, Store(':memory:'), sp, rise=lambda sym, t: 16.0)
    lv.minute('XUSDT', 600, 100.0)
    spot_at(sp, 10.0, 9.9)
    assert lv.quote('XUSDT', 96.9, 665) is None
    lv.rise = lambda sym, t: 14.9
    lv.minute('XUSDT', 660, 100.0)
    spot_at(sp, 10.0, 9.9, t=660)
    assert lv.quote('XUSDT', 96.9, 725) is not None


def test_rise_24h_from_the_ring():
    t0 = 1_800_000_000 // 60 * 60
    n = 1500
    times = np.arange(t0, t0 + n * 60, 60)
    rows = np.full((n, len(engine_mod.COLS)), np.nan)
    rows[:, engine_mod.C['close']] = 100.0
    rows[-1, engine_mod.C['close']] = 120.0
    ring = engine_mod.Ring(n, times, rows)
    eng = SimpleNamespace(rings={'XUSDT': ring})
    assert abs(Engine.rise_24h(eng, 'XUSDT', int(times[-1])) - 20.0) < 1e-9
    assert Engine.rise_24h(eng, 'XUSDT', int(times[50])) is None          # no minute 1440 earlier
    assert Engine.rise_24h(eng, 'YUSDT', int(times[-1])) is None


def make_engine(s, store, paper, lv, quotes, intents=None, withdrawn=None, armed=False, strategy='ladder', entered=None):
    async def withdraw_wick(cids):
        withdrawn.extend(cids)
        return len(cids)

    async def enter_ladder(sym, rungs, decision, parts):
        entered.append((sym, [r['pct'] for r in rungs], decision, parts))
        return len(rungs)
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1,
                           state=dict(positions={}, intents=intents or {}), withdraw_wick=withdraw_wick,
                           enter_ladder=enter_ladder, error=lambda e: None)
    eng = SimpleNamespace(settings=s, paper=paper, ladder=lv, wick=None, pump=None, cascade=None, real=real, errors={},
                          model=None, store=store, universe=[], spot=lv.spot, spot_withdrawing=set(),
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    eng.withdraw_ladder_real = lambda sym, key, cids, d: Engine.withdraw_ladder_real(eng, sym, key, cids, d)
    return eng


def placed(s=None):
    s = s or Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    sp = make_spot()
    lv = live(s, store, sp)
    lv.minute('XUSDT', 600, 100.0)
    spot_at(sp, 10.0, 9.9)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=666)}
    return s, store, paper, sp, lv, quotes


def test_paper_rungs_fill_into_one_trade_and_the_rest_lapses():
    s, store, paper, sp, lv, quotes = placed()
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    p = paper.positions['Y']['XUSDT']
    assert p['pending'] and [r['state'] for r in p['rungs']] == ['wait'] * 3
    d = p['decision']
    assert d['strategy'] == 'ladder' and d['no_take'] and d['hold_min'] == 60 and d['ref_t'] == 600
    assert paper.tick('XUSDT', 95.0, 95.1, 668) == [] and paper.positions['Y']['XUSDT']['pending']
    paper.tick('XUSDT', 93.9, 94.0, 670)                                   # -6 % filled
    assert not p['pending'] and p['opened'] == 670 and abs(p['entry'] - 94.0) < 1e-9
    assert abs(p['margin'] - 100 / 3) < 1e-6 and abs(p['qty'] - (100 / 3) * 10 / 94.0) < 1e-6
    paper.tick('XUSDT', 91.9, 92.0, 680)                                   # -8 % filled: one trade, average entry
    q1, q2 = (100 / 3) * 10 / 94.0, (100 / 3) * 10 / 92.0
    assert abs(p['entry'] - (94 * q1 + 92 * q2) / (q1 + q2)) < 1e-6 and abs(p['margin'] - 200 / 3) < 1e-6
    assert abs(p['stop'] - p['entry'] * (1 - s.ladder_stop_pct(10) / 100)) < 1e-9
    paper.tick('XUSDT', 92.5, 92.6, 730)                                   # expiry 722: -10 % lapses, the trade stays
    assert [r['state'] for r in p['rungs']] == ['filled', 'filled', 'miss'] and 'XUSDT' in paper.positions['Y']
    trade = paper.close('Y', 'XUSDT', 95.0, 'TIME_60', 670 + 3600)
    assert trade['pnl'] > 0 and abs(trade['fees'] - (p['entry'] * p['qty'] * s.maker_fee + 95.0 * (1 - s.slippage) * p['qty'] * s.taker_fee)) < 1e-9


def test_nothing_filled_is_a_miss_and_the_slot_is_free_again():
    s, store, paper, sp, lv, quotes = placed()
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    assert paper.can_open('Y', 'ZUSDT', 5, 667) == 'max positions'        # one trade at a time (owner 5.11)
    paper.tick('XUSDT', 96.0, 96.1, 723)
    assert 'XUSDT' not in paper.positions['Y'] and paper.can_open('Y', 'ZUSDT', 5, 724) is None


def test_spot_withdraws_rungs_on_paper_and_real():
    s, store, paper, sp, lv, quotes = placed()
    intents = {'c6': dict(symbol='XUSDT', limit=True, ctx=dict(decision=dict(strategy='ladder', ref_t=600, rung_pct=6.0))),
               'c10': dict(symbol='XUSDT', limit=True, ctx=dict(decision=dict(strategy='ladder', ref_t=600, rung_pct=10.0)))}
    withdrawn = []

    async def go():
        eng = make_engine(s, store, paper, lv, quotes, intents=intents, withdrawn=withdrawn)
        await Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666)
        p = paper.positions['Y']['XUSDT']
        sp.trade('XUSDT', 668, 9.55)                                       # spot -4.5 %: the -6 % rung (limit 4 %)
        Engine.ladder_spot_check(eng, 'XUSDT', 668)
        await asyncio.sleep(0)
        assert [r['state'] for r in p['rungs']] == ['withdrawn', 'wait', 'wait'] and withdrawn == ['c6']
        paper.tick('XUSDT', 91.9, 92.0, 670)                               # -8 % fills
        sp.trade('XUSDT', 671, 9.15)                                       # spot -8.5 %: -10 % goes, the trade stays
        Engine.ladder_spot_check(eng, 'XUSDT', 671)
        await asyncio.sleep(0)
        assert [r['state'] for r in p['rungs']] == ['withdrawn', 'filled', 'withdrawn'] and not p['pending']
        assert abs(p['entry'] - 92.0) < 1e-9 and 'c10' in withdrawn
    asyncio.run(go())


def test_spot_withdrawing_every_rung_removes_the_waiting_trade():
    s, store, paper, sp, lv, quotes = placed()
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    sp.trade('XUSDT', 668, 9.1)
    Engine.ladder_spot_check(eng, 'XUSDT', 668)
    assert 'XUSDT' not in paper.positions['Y']


def test_real_follows_ladder_and_auto():
    s, store, paper, sp, lv, quotes = placed()
    entered = []
    eng = make_engine(s, store, paper, lv, quotes, armed=True, strategy='auto', entered=entered)
    assert 'ladder' in engine_mod.real_rules(eng)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    ((sym, pcts, decision, parts),) = entered
    assert sym == 'XUSDT' and pcts == [6.0, 8.0, 10.0] and parts == 3 and decision['strategy'] == 'ladder'
    for st, want in (('ladder', True), ('wick', False)):
        e2 = make_engine(s, store, paper, lv, quotes, armed=True, strategy=st)
        e2.wick = object()
        assert engine_mod.real_follows(e2, 'ladder') is want
    assert RealSettings(strategy='ladder').strategy == 'ladder'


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


def fill_add(fake, cid):
    """A rung fills on the fake exchange: the long grows, the exchange entry is the average."""
    o = fake.orders[cid]
    params, price = o['params'], float(o['params']['price'])
    q = float(params['quantity'])
    old = fake.amt
    fake.entry = price if not old else (fake.entry * old + price * q) / (old + q)
    fake.side = 'LONG'
    fake.amt = round(old + q, 9)
    o.update(status='FILLED', executedQty=params['quantity'], avgPrice=str(price))
    fake.fills.append(dict(orderId=o['orderId'], side='BUY', qty=params['quantity'], price=str(price),
                           commission=str(q * price * 0.0002), commissionAsset='USDT', realizedPnl='0',
                           time=int(time.time() * 1000), positionSide=params['positionSide']))


def test_real_ladder_places_rungs_with_a_share_each_and_merges_fills(fake_real):
    r, fake = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=30, leverage=10, active_bots=1, strategy='ladder'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='ladder', no_take=True, hold_min=60, ref_t=600, t=time.time(), stop_pct=8.8)
        n = await r.enter_ladder('ABCUSDT', [dict(pct=6.0, level=94.0), dict(pct=8.0, level=92.0), dict(pct=10.0, level=90.0)], dec, 3)
        assert n == 3 and len(r.state['intents']) == 3 and r.free_slots() < 0
        orders = sorted((float(o['params']['price']), float(o['params']['quantity']), o['params']['timeInForce'])
                        for o in fake.orders.values())
        assert orders == [(90.0, 1.111, 'GTX'), (92.0, 1.086, 'GTX'), (94.0, 1.063, 'GTX')]   # 10 USDT x 10x each
        assert not await r.enter('ABCUSDT', 'LONG', 5, dict(target='scalp15', strategy='wick', limit_price=92.0))   # coin busy
        by_pct = {it['ctx']['decision']['rung_pct']: cid for cid, it in r.state['intents'].items()}
        stop_pct = r.state['intents'][by_pct[6.0]]['ctx']['stop_pct']
        assert abs(stop_pct - r.settings.ladder_stop_pct(10, 0.01)) < 1e-9          # just before this coin's liquidation
        fill_add(fake, by_pct[6.0])
        await r.watchers[by_pct[6.0]]
        p = r.state['positions']['ABCUSDT']
        assert p['entry'] == 94.0 and float(p['qty']) == 1.063 and p.get('take_pct') is None
        await r.reconcile()                                                # a rung still waits: no «resized by hand»
        assert not p.get('resized') and float(p['qty']) == 1.063
        fill_add(fake, by_pct[8.0])
        await r.watchers[by_pct[8.0]]
        assert abs(float(p['qty']) - 2.149) < 1e-9 and abs(p['margin'] - 20) < 1e-6
        want = (94 * 1.063 + 92 * 1.086) / 2.149
        assert abs(p['entry'] - want) < 1e-9 and abs(p['stop'] - want * (1 - stop_pct / 100)) < 1e-9
        (guard,) = fake.algos.values()
        assert float(guard['quantity']) == 2.149 and abs(float(guard['triggerPrice']) - p['stop']) < 0.011
        r.state['intents'][by_pct[10.0]]['expires'] = time.time()
        await r.watchers[by_pct[10.0]]
        assert fake.orders[by_pct[10.0]]['status'] == 'CANCELED' and not r.state['intents']
        await r.reconcile()
        assert not p.get('resized') and float(p['qty']) == 2.149
    asyncio.run(go())
