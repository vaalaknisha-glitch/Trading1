"""Owner 21.11.2026 15:14 PC «Канал: модель 20 %» (kanal_core.py = the research code, kanal.py, kanal_train.py, engine
kanal_*): paper KN = the limit on the channel line, stop behind the line, take = the first target, 3 days; real = the same
limit, no stop of the strategy (only the emergency stop before the liquidation), the take as a trailing stop on Binance."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import config, engine as engine_mod, kanal, kanal_core as KC, real as real_mod
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import Real, RealSettings

HERE = Path(__file__).parent / 'fixtures_kanal'
SYM = 'ABCUSDT'


def xrp():
    return np.load(HERE / 'xrp_5m_50d.npz')['B']


def test_core_gives_the_research_trades():
    """XRP 5m, the last 25 of 50 days: the bot's replay gives the trades the research run k22_26 gave (checked 21.11) and the
    strict labels (in the fill bar only the stop counts)."""
    B = xrp()
    want = json.loads((HERE / 'xrp_run_coin.json').read_text())
    got = KC.run_coin('XRP', B, 900, B[0, 0] + 25 * 86400, True)
    assert [(r['t'], r['kind']) for r in got] == [(w['t'], w['kind']) for w in want]
    for r, w in zip(got, want):
        assert np.isclose(r['e'], w['e'], atol=1e-12) and np.isclose(r['st'], w['st'], atol=1e-12)
        assert np.isclose(r['tg'], w['tg'], atol=1e-12) and np.isclose(r['u'], w['u'], atol=1e-8) and r['why'] == w['why']
        assert len(r['x']) == len(KC.BASE)


def full_orders(R, tf):
    T, O, H, L, C, _ = R
    sc = KC.Scan(tf)
    ad = KC.daily_ad(T, H, L, C)
    isP = sc.prepare(H, L)
    return {int(T[n]): [(o['kind'], round(o['lim'], 10), round(o['st'], 10)) for o in sc.step(T, O, H, L, C, n, ad, isP)]
            for n in range(60, len(T))}


@pytest.mark.parametrize('tf', [900, 3600])
def test_live_chan_after_a_restart_equals_the_full_replay(tf):
    """The live channel state is not saved: after a (re)start the last WARM bars are replayed; from then on, bar by bar,
    the limits must be those of one pass over the whole history (the state resets at every pivot)."""
    T, O, H, L, C, V = KC.bars(xrp(), tf)
    rows = np.column_stack([T, O, H, L, C, V])
    full = full_orders((T, O, H, L, C, V), tf)
    keep = (kanal.DAYS15 * 96) if tf == 900 else kanal.DAYS1H * 24
    start = len(T) - (300 if tf == 900 else 120)
    c = kanal.Chan(tf)
    c.put(rows[:start], keep)
    same = n = 0
    for k in range(start, len(T) + 1):
        if k > start:
            c.put(rows[k - 1:k], keep)
        if len(c.rows) < 300:
            continue
        got = [(o['kind'], round(o['lim'], 10), round(o['st'], 10)) for o in c.step()]
        n += 1
        same += got == full[int(T[k - 1])]
    assert n > 50 and same == n


def live(tmp_path, thr=0.5, pu=1.0):
    s = Settings()
    k = kanal.Live(Store(tmp_path / 'v.sqlite'), s)
    k.model = SimpleNamespace(predict=lambda X: np.full(len(X), pu))
    k.meta = dict(threshold=thr, trained=1.0)
    return s, k


def order(sd=1, lim=1.0, st=0.99, tn=1_790_001_000 // 900 * 900, W2=0.04):
    return dict(kind='in_t3_slope', sd=sd, lim=lim, st=st, W2=W2, w=W2, mid1=lim + sd * W2 / 2, n=500, tn=tn, up=1, a=0.05,
                lo1=lim if sd == 1 else lim - W2, hi1=lim + W2 if sd == 1 else lim,
                f=dict(dep=0.1, ln=40, wp=4.0, wa=0.8, nopp=2, bars_t=12, touch=3, slope=0.5, pos8=0.5, bigc=0.6, counter=0, long=sd == 1))


def hours(k, sym, t, rng=0.03, n=24 * 32, q=5e6):
    """1-hour bars before t: high - low = rng of the close, turnover q a bar (120 M a day)."""
    T = np.arange(t // 3600 * 3600 - n * 3600, t // 3600 * 3600, 3600, dtype=float)
    C = np.full(n, 1.0)
    c = kanal.Chan(3600)
    c.rows = np.column_stack([T, C, C * (1 + rng / 2), C * (1 - rng / 2), C, np.full(n, q)])
    k.h1[sym] = c


def put15(k, sym, orders, tn):
    c = kanal.Chan(900)
    c.last = tn - 900
    c.orders = orders
    k.q15[sym] = c


def test_gate_filters_model_and_ban(tmp_path):
    s, k = live(tmp_path)
    tn = 1_790_001_000 // 900 * 900
    hours(k, SYM, tn)
    put15(k, SYM, [order(tn=tn)], tn)
    uni = [SYM]
    cand, why = k.gate(SYM, tn, 1.02, 48e6, uni)
    assert len(cand) == 1 and why == ''
    pu, o, tg, x = cand[0]
    assert tg == KC.take1(o, 1.0) and len(x) == 16 and np.isclose(x[0], -(1.0 - 1.02) / 0.04)     # mv
    assert k.gate(SYM, tn + 900, 1.02, 48e6, uni)[0] == []                                 # the next window: not these limits
    assert k.gate(SYM, tn, 1.02, 48e6, ['XYZUSDT'])[1] == 'не в списке бота'
    assert 'оборот' in k.gate(SYM, tn, 1.02, 500e6, uni)[1]
    hours(k, SYM, tn, rng=0.015)
    assert 'часовой ход' in k.gate(SYM, tn, 1.02, 48e6, uni)[1]
    hours(k, SYM, tn)
    put15(k, SYM, [order(lim=12.0, st=11.9, tn=tn)], tn)
    assert 'цена' in k.gate(SYM, tn, 12.0, 48e6, uni)[1]
    put15(k, SYM, [order(tn=tn)], tn)
    k.fills1h[SYM] = [[tn - 1200, 1]]                          # a 1-hour fill of the same side 20 min ago: banned
    assert 'запрет 1h' in k.gate(SYM, tn, 1.02, 48e6, uni)[1]
    k.fills1h[SYM] = [[tn - 1200, 1], [tn - 600, -1]]          # and one of the other side: allowed
    assert len(k.gate(SYM, tn, 1.02, 48e6, uni)[0]) == 1
    k.fills1h[SYM] = [[tn - 4000, 1]]                          # more than an hour ago: allowed
    assert len(k.gate(SYM, tn, 1.02, 48e6, uni)[0]) == 1
    k.model = SimpleNamespace(predict=lambda X: np.full(len(X), 0.1))
    assert 'ниже порога' in k.gate(SYM, tn, 1.02, 48e6, uni)[1]
    k.model = None
    assert k.gate(SYM, tn, 1.02, 48e6, uni)[1] == 'модель ещё не обучена'
    hours(k, 'BTCUSDT', tn)
    assert k.gate('BTCUSDT', tn, 1.02, 48e6, None)[1] in ('нет лимиток канала', 'крупная монета')


def test_line_below_zero_is_skipped_not_an_error(tmp_path):
    """Owner 22.11 IDOLUSDT: the lower line of a falling channel wider than the price is below zero (-0.006238...); the take
    ladder raised «ValueError: expected a positive input» for the whole coin. Now that limit is skipped, the short stays."""
    s, k = live(tmp_path)
    tn = 1_790_001_000 // 900 * 900
    hours(k, SYM, tn)
    with pytest.raises(ValueError):
        KC.take1(order(lim=-0.006238222222222224, st=-0.0102, tn=tn), -0.006238222222222224)
    put15(k, SYM, [order(lim=-0.006238222222222224, st=-0.0102, tn=tn)], tn)
    cand, why = k.gate(SYM, tn, 1.02, 48e6, [SYM])
    assert cand == [] and why == 'линия канала ниже нуля'
    short = order(sd=-1, lim=1.0, st=1.01, tn=tn)
    put15(k, SYM, [order(lim=-0.006238222222222224, st=-0.0102, tn=tn), short], tn)
    cand, why = k.gate(SYM, tn, 1.02, 48e6, [SYM])
    assert [c[1]['sd'] for c in cand] == [-1]


def test_one_hour_fills_from_five_minute_bars(tmp_path):
    s, k = live(tmp_path)
    c = kanal.Chan(3600)
    c.last = 1_790_000_000 // 3600 * 3600 - 3600
    c.orders = [order(sd=1, lim=1.0), order(sd=-1, lim=1.1)]
    k.h1[SYM] = c
    h0 = c.last + 3600
    k.five1h(SYM, np.array([h0, h0 + 300]), np.array([1.05, 1.06]), np.array([1.01, 0.999]))
    assert k.fills1h[SYM] == [[h0 + 300, 1]]
    k.five1h(SYM, np.array([h0 + 300, h0 + 600]), np.array([1.06, 1.2]), np.array([0.999, 1.0]))
    assert k.fills1h[SYM] == [[h0 + 300, 1], [h0 + 600, -1]]       # each limit fills once
    assert not k.banned(SYM, h0 + 900, 1)                         # both sides in the last hour
    assert k.banned(SYM, h0 + 500, 1)


def make(tmp_path, armed=False, strategy='kanal', strategies=None, now=1_790_001_000):
    s = Settings()
    store = Store(tmp_path / 'v.sqlite')
    paper = Paper(store, s)
    k = kanal.Live(store, s)
    k.meta = dict(threshold=0.5, trained=1.0)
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
    quotes = {SYM: dict(bid=1.02, ask=1.0201, t=now)}
    eng = SimpleNamespace(settings=s, paper=paper, kanal=k, real=real, errors={}, store=store, universe=[SYM],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: now), rings={})
    for name in ('kanal_apply', 'kanal_mine', 'kanal_five_needed'):
        setattr(eng, name, getattr(Engine, name).__get__(eng))
    return s, eng, paper, k, entered, withdrawn


def test_paper_limit_stop_take_and_withdraw(tmp_path):
    now = 1_790_001_000
    tn = now // 900 * 900
    s, eng, paper, k, entered, withdrawn = make(tmp_path, armed=True, strategy='auto', now=now)
    o = order(tn=tn)
    tg = KC.take1(o, 1.0)
    asyncio.run(Engine.kanal_apply(eng, SYM, tn, [(0.9, o, tg, [0.0] * 16)], '', now))
    p = paper.positions['KN'][SYM]
    d = p['decision']
    assert p['pending'] and p['limit'] == 1.0 and np.isclose(p['stop'], 0.99) and np.isclose(p['stop_pct'], 1.0)
    assert d['strategy'] == 'kanal' and d['hold_min'] == 4320 and d['fill_through'] == 0.0005
    assert np.isclose(d['fixed_take_pct'], (tg - 1) * 100, atol=1e-4) and d['wid'] == kanal.wid(SYM, o)
    assert p['expires'] == tn + 900                          # the end of the 15-minute window
    assert entered == []                                     # «Авто» does not take it (kanal_in_auto False)
    paper.pending('KN', SYM, p, 1.0, 1.0001, now + 5)          # at the line, not 0.05 % past it: no fill
    assert p['pending']
    asyncio.run(Engine.kanal_apply(eng, SYM, tn + 300, [], 'модель ниже порога', now + 300))
    assert SYM not in paper.positions['KN']                  # the next 5-minute part did not pass: withdrawn


def test_real_limit_trailing_take_no_stop_no_timer_when_ticked(tmp_path):
    now = 1_790_001_000
    tn = now // 900 * 900
    s, eng, paper, k, entered, _ = make(tmp_path, armed=True, strategy='some', strategies=['kanal'], now=now)
    o = order(tn=tn)
    asyncio.run(Engine.kanal_apply(eng, SYM, tn, [(0.9, o, KC.take1(o, 1.0), [0.0] * 16)], '', now))
    assert len(entered) == 1
    sym, side, stop_pct, d = entered[0]
    assert side == 'LONG' and d['limit_price'] == 1.0 and d['stop_before_liq'] and d['owner_stop']
    assert d['hold_min'] is None and d['trail_cb'] == 0.1 and d['limit_s'] == tn + 900 - now


def test_price_already_past_the_line_places_nothing(tmp_path):
    now = 1_790_001_000
    tn = now // 900 * 900
    s, eng, paper, k, entered, _ = make(tmp_path, armed=True, strategy='some', strategies=['kanal'], now=now)
    eng.feed.quotes[SYM] = dict(bid=0.999, ask=0.9995, t=now)
    o = order(tn=tn)
    asyncio.run(Engine.kanal_apply(eng, SYM, tn, [(0.9, o, KC.take1(o, 1.0), [0.0] * 16)], '', now))
    assert SYM not in paper.positions['KN'] and entered == []


class Client:
    def __init__(self, fail=None):
        self.sent, self.fail = [], fail

    async def call(self, method, path, params=None, signed=True):
        self.sent.append((method, path, dict(params or {})))
        if self.fail:
            raise real_mod.LiveError(self.fail, 'x')
        return {}


def real_position(tmp_path, fail=None):
    r = Real(Settings(), path=tmp_path / 'real.sqlite')
    r.client = Client(fail)
    p = dict(symbol=SYM, side='LONG', qty='100', entry=1.0, tick='0.0001', position_side='BOTH', take_pct=0.8,
             decision=dict(target='scalp15', strategy='kanal', trail_cb=0.1, fixed_take_pct=0.8))
    r.state['positions'][SYM] = p
    return r, p


def test_real_take_is_a_trailing_stop_on_binance(tmp_path):
    r, p = real_position(tmp_path)
    asyncio.run(r.place_take(p))
    (m, path, q), = r.client.sent
    assert (m, path) == ('POST', '/fapi/v1/algoOrder')
    assert q['type'] == 'TRAILING_STOP_MARKET' and q['algoType'] == 'CONDITIONAL' and q['side'] == 'SELL'
    assert q['activatePrice'] == '1.008' and q['callbackRate'] == '0.1' and q['reduceOnly'] == 'true' and q['quantity'] == '100'
    assert p['trail_algo'] == q['clientAlgoId'] and not p.get('take_order')
    asyncio.run(r.place_take(p))                               # placed once
    assert len(r.client.sent) == 1


def test_trailing_refused_past_the_activation_closes_at_market(tmp_path, monkeypatch):
    r, p = real_position(tmp_path, fail=-2021)
    closed = []

    async def close_position(sym, reason):
        closed.append((sym, reason))
    monkeypatch.setattr(r, 'close_position', close_position)
    asyncio.run(r.place_take(p))
    assert closed == [(SYM, 'TAKE')] and not p.get('trail_algo')


def test_settings_account_and_real_list():      # owner 27.11: conserved in production; checked as if live (conftest)
    s = Settings()
    assert s.kanal and s.kanal_on() and not s.kanal_in_auto and s.kanal_hold_min == 3 * 24 * 60 and s.kanal_trail_cb == 0.1
    a = s.kanal_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('KN', 100.0, 10, 10)
    assert 'KN' in Paper(Store(':memory:'), s).accounts
    assert 'kanal' in config.REAL_ACTIVE and real_mod.real_allowed(dict(strategy='kanal'))
    assert RealSettings(strategy='some', strategies=['kanal']).strategies == ['kanal']
    eng = SimpleNamespace(settings=s, kanal=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'kanal' in engine_mod.real_rules(eng) and not engine_mod.real_follows(eng, 'kanal')
    eng.real.limits = RealSettings(strategy='some', strategies=['kanal'])
    assert engine_mod.real_follows(eng, 'kanal')


def test_strict_label_take_only_from_the_next_bar():
    h5 = np.array([1.02, 1.03, 1.0])
    l5 = np.array([0.98, 1.0, 1.0])
    c5 = np.array([1.0, 1.0, 1.0])
    u, why, q = KC.label(h5, l5, c5, 0, 1, 1.0, 0.99, 1.01)    # fill bar reaches both: the stop
    assert why == 'stop' and q == 0 and np.isclose(u, (-1.0 - 0.1) * 10)
    l5[0] = 0.995                                              # fill bar reaches only the take: it waits for the next bar
    u, why, q = KC.label(h5, l5, c5, 0, 1, 1.0, 0.99, 1.01)
    assert why == 'take' and q == 1 and np.isclose(u, (1.0 - 0.04) * 10)
