"""Owner 5.11 20:08 PC «Шорт после фандинга» (funding_short.py): predicted funding <= -1 % on a coin of the list -> SHORT
so the order reaches Binance ~0.1 s after the settlement (never before), exit at market 5 min later; paper G (100 USDT, 10x,
one trade), real on the owner's choice and in «Авто»."""
import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import engine as engine_mod, funding_short, ladder, real as real_mod
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

T = 1_800_000_000 - 1_800_000_000 % 3600          # a settlement at a whole hour


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.funding_on() and (s.funding_rate_max, s.funding_arrive_s, s.funding_hold_min) == (-0.01, 0.10, 5)
    a = s.funding_account()
    assert a.name == 'G' and a.leverage == 10 and a.max_positions == 5 and np.isclose(a.margin, 100.0)   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    assert 'G' in Paper(Store(':memory:'), s).accounts
    assert RealSettings(strategy='fundshort').strategy == 'fundshort'
    assert not Settings(fundshort=False).funding_on()


def test_sync_keeps_the_fastest_round_trip():
    live = funding_short.Live(Store(':memory:'), Settings())
    clock = iter([100.0, 100.4, 200.0, 200.26, 300.0, 300.3, 400.0, 400.5, 500.0, 500.28, 501.0])
    srv = iter([100_250.0, 200_330.0, 300_400.0, 400_400.0, 500_400.0])    # Binance 0.2 s ahead at the fastest

    async def server_ms():
        return next(srv)
    asyncio.run(live.sync(server_ms, clock=lambda: next(clock)))
    assert np.isclose(live.rtt, 0.26) and np.isclose(live.one_way, 0.13) and np.isclose(live.offset, 0.2)
    # the order leaves one way before settlement + 0.1 s, on the PC clock
    assert np.isclose(live.send_at(T), T + 0.10 - 0.13 - 0.2)
    assert np.isclose(live.local(T), T - 0.2)


def marks(now):
    return {'AUSDT': dict(r=-0.012, T=T, t=now, p=1.0), 'BUSDT': dict(r=-0.02, T=T, t=now, p=2.0),
            'CUSDT': dict(r=-0.009, T=T, t=now, p=3.0),                     # above the threshold
            'DUSDT': dict(r=-0.05, T=T, t=now, p=4.0),                      # not in the list
            'EUSDT': dict(r=-0.03, T=T + 3600, t=now, p=5.0),               # settles later
            'FUSDT': dict(r=-0.04, T=T, t=now - 120, p=6.0)}                 # stale


def test_candidates_most_negative_first_list_only_fresh_only():
    live = funding_short.Live(Store(':memory:'), Settings())
    uni = {'AUSDT', 'BUSDT', 'CUSDT', 'EUSDT', 'FUSDT'}
    now = T - 2.5
    assert live.next_settlement(marks(now), uni, now) == T
    assert [g['symbol'] for g in live.candidates(marks(now), uni, T, now)] == ['BUSDT', 'AUSDT']
    assert live.next_settlement(marks(now), uni, T + 1) == T + 3600
    assert [g['symbol'] for g in live.look(marks(now), uni, now)] == ['EUSDT', 'BUSDT', 'AUSDT']


def make_engine(s, store, paper, quotes, strategy='fundshort', armed=True, entered=None):
    entered = [] if entered is None else entered

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, state=dict(positions={}),
                           enter=enter, error=lambda exc: None, skipped=[])
    live = funding_short.Live(store, s)
    live.offset, live.one_way = 0.0, 0.0
    eng = SimpleNamespace(settings=s, paper=paper, fundshort=live, pump=None, wick=None, cascade=None, premium=None, ladder=None,
                          spotopen=None, majors=None, real=real, errors={}, model=None, store=store, universe=['XUSDT'],
                          feed=SimpleNamespace(quotes=quotes, now=time.time), rings={})
    return eng, entered


def test_engine_paper_g_after_the_settlement_real_timed_and_exit_after_5_min():
    s = Settings(funding_paper_lag_s=0.05, funding_arrive_s=0.05)
    store = Store(':memory:')
    paper = Paper(store, s)
    settle = time.time() + 0.1
    quotes = {'XUSDT': dict(bid=10.0, ask=10.001, t=time.time())}
    eng, entered = make_engine(s, store, paper, quotes)
    asyncio.run(Engine.enter_fundshort(eng, dict(symbol='XUSDT', rate=-0.015), settle))
    p = paper.positions['G']['XUSDT']
    assert p['opened'] >= settle + 0.1 - 0.02                        # paper: after arrival + lag, never before the settlement
    assert p['side'] == 'SHORT' and np.isclose(p['margin'], 100.0) and np.isclose(p['stop_pct'], s.ladder_stop_pct(10))
    assert p['stop'] < p['liquidation']
    ladder.setup(p, s)
    assert p['take_pct'] is None
    ((sym, side, stop_pct, dec),) = entered
    assert (sym, side, dec['strategy'], dec['max_leverage'], dec['stop_before_liq']) == ('XUSDT', 'SHORT', 'fundshort', 10, True)
    assert np.isclose(dec['send_at'], settle + 0.05) and dec['late_s'] == s.funding_late_s and dec['hold_min'] == 5
    assert eng.fundshort.recent[-1]['what'] == 'вход + реал' and not eng.errors
    # exit on its 5-minute timer (from the arrival), whatever happens before
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    paper.since = lambda account: None
    t0 = dec['t']
    quotes['XUSDT'].update(bid=9.8, ask=9.801, t=t0 + 4 * 60)
    eng.feed.now = lambda: quotes['XUSDT']['t']
    asyncio.run(Engine.exits(eng, t0 + 4 * 60))
    assert 'XUSDT' in paper.positions['G']
    quotes['XUSDT']['t'] = t0 + 5 * 60 + 4
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['G']
    tr = store.trades('G')[0]
    assert tr['reason'] == 'TIME_5' and tr['pnl'] > 0 and tr['funding'] == 0     # opened after the settlement: no funding


def test_pause_and_no_quote():
    s = Settings(funding_paper_lag_s=0, funding_arrive_s=0.03)
    store = Store(':memory:')
    eng, entered = make_engine(s, store, Paper(store, s), {}, armed=False)
    asyncio.run(Engine.enter_fundshort(eng, dict(symbol='XUSDT', rate=-0.02), time.time()))
    assert eng.fundshort.recent[-1]['what'] == 'нет котировки' and not entered


def test_real_follows_fundshort_and_auto():
    s = Settings()
    eng = SimpleNamespace(settings=s, pump=object(), wick=None, cascade=None, premium=None, ladder=None, spotopen=None,
                          majors=None, fundshort=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'fundshort' in engine_mod.real_rules(eng) and engine_mod.real_follows(eng, 'fundshort')
    eng.settings = Settings(funding_in_auto=False)
    assert not engine_mod.real_follows(eng, 'fundshort')
    eng.real.limits = RealSettings(strategy='fundshort')
    assert engine_mod.real_strategy(eng) == 'fundshort' and engine_mod.real_follows(eng, 'fundshort')
    eng.fundshort = None
    assert 'fundshort' not in engine_mod.real_rules(eng)


# ---------------------------------------------------------------------- real on a fake Binance
@pytest.fixture
def fake_real(tmp_path, monkeypatch):
    from test_vivaly_real import Fake
    fake = Fake()
    sent = []
    call = fake.call

    async def timed(method, path, params=None, signed=True, **kw):
        if method == 'POST' and path == '/fapi/v1/order':
            sent.append(time.time())
        return await call(method, path, params, signed, **kw)
    fake.call = timed
    monkeypatch.setattr(real_mod, 'Client', lambda key, secret: fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: False)
    monkeypatch.setattr(real_mod.keystore, 'available', lambda: False)
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    return r, fake, sent


def dec(send_at, late_s=0.15):
    return dict(target='scalp15', strategy='fundshort', market=True, no_take=True, t=send_at, hold_min=5,
                stop_before_liq=True, stop_pct=8.8, max_leverage=10, send_at=send_at, late_s=late_s)


def test_real_market_short_leaves_at_send_at_never_before(fake_real):
    r, fake, sent = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=10, active_bots=1, strategy='fundshort'))
        await r.arm(True)
        at = time.time() + 0.3
        assert await r.enter('ABCUSDT', 'SHORT', 8.8, dec(at))
        assert sent and at <= sent[0] < at + 0.1                         # waited for its moment
        p = r.state['positions']['ABCUSDT']
        assert p['side'] == 'SHORT' and abs(p['stop_pct'] - r.settings.ladder_stop_pct(10, 0.01)) < 1e-9
    asyncio.run(go())


def test_real_too_late_is_skipped(fake_real):
    r, fake, sent = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=10, active_bots=1, strategy='fundshort'))
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'SHORT', 8.8, dec(time.time() - 1.0))
        assert not sent and 'ABCUSDT' not in r.state['positions']
        assert 'опоздали' in r.skipped[-1]['reason']
    asyncio.run(go())
