"""Owner 6.11 05:52 PC «Уровни v5т» (urovni.py): zones of the 4h / 1d (and 1h) pivots of 60 days, a fresh one-sided touch
and a pull-back -> a resting limit 10 % inside the zone ('c0') or a market entry on the 5-minute confirmation ('h1'); take
at the next zone, exit on a 5-minute close beyond the zone, 8 h rule, hard stop -8 % never beyond the liquidation.
Paper V (100 USDT, 10x, 1 trade); real only when the owner ticks it."""
import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vivaly import engine as engine_mod, ladder, real as real_mod, urovni
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings, liquidation_distance
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'
A = 0.01                                                   # the ATR of the hour (1 %)
ZS = [dict(lo=99.0, hi=101.0, w=8.0), dict(lo=106.0, hi=107.0, w=6.0)]


def test_settings_account_stop_and_real_choice():
    s = Settings()
    assert s.urovni_on() and not s.urovni_in_auto
    a = s.urovni_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('V', 100.0, 10, 5)   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    assert s.urovni_stop(10) == 8.0 < liquidation_distance(10, s.maintenance_margin) * 100     # 10x: −8 %, before liquidation
    assert s.urovni_stop(20) < liquidation_distance(20, s.maintenance_margin) * 100 < 8.0      # 20x: capped before it
    assert 'V' in Paper(Store(':memory:'), s).accounts
    assert 'V' not in Paper(Store(':memory:'), Settings(urovni=False)).accounts
    assert RealSettings(strategy='urovni').strategy == 'urovni'
    assert RealSettings(strategy='some', strategies=['urovni']).strategies == ['urovni']


def test_pivots_hourly_and_zones():
    h = np.array([1, 2, 3, 9, 3, 2, 1, 2, 3], float)
    l = h - 0.5
    price, bar, known = urovni.pivots(h, l, 2)
    assert 9.0 in price and 3 in bar and known[list(bar).index(3)] == 6           # a high pivot, known k + 1 bars later
    t = np.arange(0, 3 * 3600, 60, dtype=np.int64)
    x = np.full((len(t), len(COLS)), np.nan)
    x[:, C['high']], x[:, C['low']], x[:, C['close']] = 2.0, 1.0, 1.5
    x[70, C['high']] = 5.0
    H, hh, ll, cc = urovni.hourly(t, x)
    assert list(H) == [0, 1, 2] and list(hh) == [2.0, 5.0, 2.0] and list(ll) == [1.0, 1.0, 1.0]
    # a 1d pivot cluster: the 4h / 1d bars of 60 days with three equal lows -> one zone with their weight
    hours = np.arange(0, 70 * 24, dtype=np.int64)
    base = 100 + 10 * np.sin(hours / 24 / 5)
    zh, zl, zc = base * 1.005, base * 0.995, base
    a, zs = urovni.zones(hours, zh, zl, zc, int(hours[-1]) + 1, urovni.CFG['c0'])
    assert a is not None and zs and all(z['w'] >= urovni.CFG['c0']['wmin'] for z in zs)
    assert all(zs[i]['lo'] <= zs[i + 1]['lo'] for i in range(len(zs) - 1))


def test_merge_combines_an_hour_cut_between_disk_and_ring():
    old = (np.array([0, 1]), np.array([5.0, 7.0]), np.array([1.0, 3.0]), np.array([4.0, 6.0]))     # disk: hour 1 cut
    new = (np.array([1, 2]), np.array([6.0, 9.0]), np.array([2.0, 8.0]), np.array([5.5, 8.5]))     # ring: from mid hour 1
    H, h, l, c = urovni.merge(old, new)
    assert list(H) == [0, 1, 2] and list(h) == [5.0, 7.0, 9.0] and list(l) == [1.0, 2.0, 8.0] and list(c) == [4.0, 5.5, 8.5]


def series(n_above=800):
    """Minutes: n_above at 105 (clean, well above the zone 99-101), then the touch (low 101.0) and the pull-back."""
    h = np.r_[np.full(n_above, 105.1), 101.6, 101.5]
    l = np.r_[np.full(n_above, 104.9), 101.0, 101.2]
    c = np.r_[np.full(n_above, 105.0), 101.5, 101.3]
    return h, l, c


def test_track_touch_pull_back_and_take_at_the_next_zone():
    h, l, c = series()
    tr = urovni.Track(urovni.CFG['c0'])
    n = len(c)
    assert tr.step(n - 2, h[:-1], l[:-1], c[:-1], A, ZS, np.empty(0), np.empty(0)) is None
    assert tr.pend == 1                                                         # the touch from above: a long waits
    g = tr.step(n - 1, h, l, c, A, ZS, np.empty(0), np.empty(0))
    assert g and g['d'] == 1 and g['ep'] == 101.3 and g['tg'] == 106.0         # the pull-back close; take = the next zone
    assert np.isclose(g['zlo'], 99 * (1 - 0.25 * A)) and np.isclose(g['zhi'], 101 * (1 + 0.25 * A))
    lim = urovni.limit_price(g)
    assert np.isclose(lim, g['zhi'] - 0.1 * (g['zhi'] - g['zlo']))             # 10 % of the zone inside its near edge
    assert np.isclose(urovni.break_price(1, g['zlo'], A, 100.0), g['zlo'] - A * 100)
    assert np.isclose(urovni.break_price(1, 50.0, A, 100.0), 95.0)             # at most 5 % from the entry


def ring_of(h, l, c, t0=10 ** 6 * 60):
    n = len(c)
    tt = t0 + np.arange(n, dtype=np.int64) * 60
    xx = np.full((n, len(COLS)), np.nan)
    xx[:, C['open']], xx[:, C['high']], xx[:, C['low']], xx[:, C['close']] = c, h, l, c
    xx[:, C['quote_volume']] = 1000.0
    xx[-70:, C['quote_volume']] = 3000.0                                       # a loud approach (vr >= 1)
    return tt, xx


def live_with_zones(s=None):
    s = s or Settings()
    u = urovni.Live(Store(':memory:'), s)
    h, l, c = series()
    tt, xx = ring_of(h, l, c)
    hour = int(tt[-1]) // 3600
    u.hours[SYM] = (np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0))
    u.span[SYM] = hour - 61 * 24
    u.zone[SYM] = {k: (hour, A, ZS) for k in urovni.CFG}
    return u, tt, xx


def test_live_minute_limit_filters_and_one_trade_per_coin():
    u, tt, xx = live_with_zones()
    assert u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1]) == []
    acts = u.minute(SYM, int(tt[-1]), tt, xx)
    assert [a['kind'] for a in acts] == ['limit'] and acts[0]['cfg'] == 'c0'
    g = acts[0]
    assert g['touch14'] == 0 and g['vr'] >= 1 and g['tk'] > 2 and g['zw'] > 1.7
    assert u.watch == []                                     # the 1h set saw the same touch: the same signal, not taken twice
    assert u.minute(SYM, int(tt[-1]), tt, xx) == []          # a minute is stepped once
    # filters
    g2 = dict(g, tg=101.5)
    ok, why = u.passes(dict(g2), tt, xx)
    assert not ok and 'тейк' in why
    u.taken.clear()
    q = xx.copy()
    q[-70:, C['quote_volume']] = 10.0                        # a quiet approach (owner rule 2)
    ok, why = u.passes(dict(g), tt, q)
    assert not ok and 'тихий' in why
    ok, why = u.passes(dict(g), tt, xx)
    assert ok
    u.taken[SYM] = g['t'] - 100
    ok, why = u.passes(dict(g), tt, xx)
    assert not ok and '6 ч' in why


def test_live_needs_60_days_of_history():
    u, tt, xx = live_with_zones()
    u.span[SYM] = int(tt[-1]) // 3600 - 30 * 24
    assert u.minute(SYM, int(tt[-1]), tt, xx) == []


def test_confirmation_of_the_1h_set():
    u = urovni.Live(Store(':memory:'), Settings())
    w = dict(symbol=SYM, d=1, ep=101.3, zlo=98.75, zhi=101.25, atr=A, tg=106.0, t=1000, until=1360, cfg='h1')
    u.watch = [dict(w)]
    assert u.confirm(SYM, 1003, 103.0) == []                                  # not a 5-minute close
    assert u.confirm(SYM, 1004, 101.9) == [] and u.watch                      # < 1 ATR beyond the near edge
    out = u.confirm(SYM, 1009, 102.4)                                         # 101.25 + 1.013 -> confirmed
    assert out and out[0]['kind'] == 'market' and u.watch == [] and u.taken[SYM] == 1000
    u.watch = [dict(w)]
    assert u.confirm(SYM, 1400, 110.0) == [] and u.watch == []                # expired after 6 h


# ---------------------------------------------------------------------- engine: paper V and real
def make_engine(s, store, paper, u, quotes, armed=False, strategy='urovni', entered=None, strategies=None):
    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return False
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy, strategies=strategies or []),
                           free_slots=lambda: 1, state=dict(positions={}, intents={}), enter=enter,
                           error=lambda e: None, save=lambda: None)
    return SimpleNamespace(settings=s, paper=paper, urovni=u, wick=None, ladder=None, cascade=None, majors=None,
                           spotopen=None, fundshort=None, premium=None, real=real, errors={}, model=None, store=store,
                           universe=[], feed=SimpleNamespace(quotes=quotes, now=lambda: quotes[SYM]['t']), rings={})


def opened_v(armed=False, strategy='urovni', entered=None, strategies=None):
    s = Settings()
    u, tt, xx = live_with_zones(s)
    store = u.store
    paper = Paper(store, s)
    u.minute(SYM, int(tt[-2]), tt[:-1], xx[:-1])                       # the touch
    (g,) = u.minute(SYM, int(tt[-1]), tt, xx)                          # the pull-back
    now = int(tt[-1]) + 65
    quotes = {SYM: dict(bid=101.3, ask=101.32, t=now)}
    eng = make_engine(s, store, paper, u, quotes, armed=armed, strategy=strategy, entered=entered, strategies=strategies)
    asyncio.run(Engine.enter_urovni(eng, g, now))
    return s, eng, paper, g, now, quotes


def test_paper_v_limit_inside_the_zone_fills_only_through_it_and_takes_at_the_next_zone():
    s, eng, paper, g, now, quotes = opened_v()
    p = paper.positions['V'][SYM]
    lim = urovni.limit_price(g)
    assert p['pending'] and np.isclose(p['limit'], lim) and p['side'] == 'LONG' and not eng.errors
    assert np.isclose(p['margin'], 100.0) and p['leverage'] == 10 and p['stop_pct'] == 8.0
    assert np.isclose(lim * (1 + p['take_pct'] / 100), 106.0)                # take = the next zone
    d = p['decision']
    assert d['strategy'] == 'urovni' and d['stop_cap_liq'] and d['limit_s'] == 6 * 3600 and d['fill_through'] == 0.0005
    assert paper.can_open('V', 'XYZUSDT', 8, now + 1) is None     # owner 10.11 23:35 PC: 5 trades at once (was 1)
    assert paper.tick(SYM, lim * (1 - 0.0004), lim * (1 - 0.0003), now + 60) == [] and paper.positions['V'][SYM]['pending']
    paper.tick(SYM, lim * (1 - 0.0006), lim * (1 - 0.0005), now + 120)       # traded 0.05 % through: filled
    p = paper.positions['V'][SYM]
    assert not p['pending'] and np.isclose(p['entry'], lim) and np.isclose(p['stop'], lim * 0.92)
    closed = paper.tick(SYM, 106.01, 106.05, now + 3600)
    assert closed and closed[0]['reason'] == 'TAKE' and np.isclose(closed[0]['exit'], 106.0) and closed[0]['pnl'] > 0


def test_paper_v_limit_missed_after_6_hours():
    s, eng, paper, g, now, quotes = opened_v()
    paper.tick(SYM, 102.0, 102.02, now + 6 * 3600 + 5)
    assert SYM not in paper.positions['V']


def exits_ready(eng, paper):
    paper.since = lambda account: None
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    eng.urovni_exit = lambda *a: Engine.urovni_exit(eng, *a)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None


def filled(eng, paper, now):
    p = paper.positions['V'][SYM]
    lim = p['limit']
    paper.tick(SYM, lim * 0.999, lim * 0.9992, now + 120)
    exits_ready(eng, paper)
    return paper.positions['V'][SYM], now + 120


def test_zone_break_on_a_5_minute_close():
    s, eng, paper, g, now, quotes = opened_v()
    p, t_fill = filled(eng, paper, now)
    brk = urovni.break_price(1, p['decision']['zlo'], A, p['entry'])
    b = (t_fill // 300 + 1) * 300
    quotes[SYM].update(bid=brk * 1.002, ask=brk * 1.0022, t=b + 4)
    asyncio.run(Engine.exits(eng, b + 60))                                    # not a 5-minute boundary: nothing
    asyncio.run(Engine.exits(eng, b))
    assert SYM in paper.positions['V']                                        # above the break level
    quotes[SYM].update(bid=brk * 0.998, ask=brk * 0.9982, t=b + 304)
    asyncio.run(Engine.exits(eng, b + 300))
    assert SYM not in paper.positions['V']
    (trade,) = eng.store.trades('V')
    assert trade['reason'] == 'ZONE_BREAK'


def test_8_hours_in_minus_moves_the_exit_to_the_entry_plus_005():
    s, eng, paper, g, now, quotes = opened_v()
    p, t_fill = filled(eng, paper, now)
    entry = p['entry']
    b = ((t_fill + s.urovni_be_after_min * 60) // 300 + 1) * 300
    quotes[SYM].update(bid=entry * 0.99, ask=entry * 0.9902, t=b + 4)
    asyncio.run(Engine.exits(eng, b))
    p = paper.positions['V'][SYM]
    assert p['u_zero'] and p['take_pct'] == 0.05 and not p.get('u_be')
    closed = paper.tick(SYM, entry * 1.0006, entry * 1.0008, b + 30)
    assert closed and closed[0]['reason'] == 'ZERO_8H' and np.isclose(closed[0]['exit'], entry * 1.0005)


def test_8_hours_in_plus_break_even_then_closed_at_015():
    s, eng, paper, g, now, quotes = opened_v()
    p, t_fill = filled(eng, paper, now)
    entry = p['entry']
    b = ((t_fill + s.urovni_be_after_min * 60) // 300 + 1) * 300
    quotes[SYM].update(bid=entry * 1.01, ask=entry * 1.0102, t=b + 4)
    asyncio.run(Engine.exits(eng, b))
    p = paper.positions['V'][SYM]
    assert p['u_be'] and not p.get('u_zero') and p['take_pct'] > 2
    quotes[SYM].update(bid=entry * 1.002, ask=entry * 1.0022, t=b + 304)
    asyncio.run(Engine.exits(eng, b + 300))
    assert SYM in paper.positions['V']                                        # +0.2 %: still above +0.15 %
    quotes[SYM].update(bid=entry * 1.001, ask=entry * 1.0012, t=b + 604)
    asyncio.run(Engine.exits(eng, b + 600))
    assert SYM not in paper.positions['V'] and eng.store.trades('V')[0]['reason'] == 'BE_8H'


def test_real_only_when_ticked_never_in_auto():
    entered = []
    s, eng, paper, g, now, quotes = opened_v(armed=True, strategy='auto', entered=entered)
    assert 'urovni' in engine_mod.real_rules(eng) and not engine_mod.real_follows(eng, 'urovni') and entered == []
    entered = []
    s, eng, paper, g, now, quotes = opened_v(armed=True, strategy='some', entered=entered, strategies=['urovni'])
    assert engine_mod.real_follows(eng, 'urovni')
    ((sym, side, stop_pct, dec),) = entered
    assert sym == SYM and side == 'LONG' and stop_pct == 8.0 and dec['stop_cap_liq'] and dec['strategy'] == 'urovni'
    assert dec['limit_price'] <= quotes[SYM]['bid'] * (1 - 0.0002) + 1e-12   # post-only: behind the bid
    assert np.isclose(dec['limit_price'] * (1 + dec['fixed_take_pct'] / 100), 106.0)
    entered = []
    s, eng, paper, g, now, quotes = opened_v(armed=True, strategy='urovni', entered=entered)
    assert len(entered) == 1


def test_take_reason_of_the_8_hour_exit():
    assert ladder.take_reason(dict(u_zero=True)) == 'ZERO_8H'
    assert ladder.take_reason(dict(take_be=True)) == 'TAKE_BE'
    assert ladder.take_reason({}) == 'TAKE'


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


@pytest.mark.parametrize('lev', [10, 20])
def test_real_urovni_limit_stop_before_liquidation_and_take(fake_real, lev):
    r, fake = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=lev, active_bots=1, strategy='urovni'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='urovni', t=time.time(), hold_min=43200, fixed_take_pct=5.0, take_pct=5.0,
                   limit_price=96.0, limit_s=21600, stop_cap_liq=True, stop_pct=8.0, zlo=95.0, zhi=97.5, atr=0.01)
        assert not await r.enter('ABCUSDT', 'LONG', 8.0, dec)
        ((cid, it),) = r.state['intents'].items()
        o = fake.orders[cid]['params']
        assert (float(o['price']), o['timeInForce'], o['side']) == (96.0, 'GTX', 'BUY')
        stop = it['ctx']['stop_pct']
        assert abs(stop - min(8.0, r.settings.ladder_stop_pct(lev, 0.01))) < 1e-9
        assert stop < liquidation_distance(lev, 0.01) * 100                  # never liquidated
        fake.fill_limit(cid)
        await r.watchers[cid]
        p = r.state['positions']['ABCUSDT']
        assert p['entry'] == 96.0 and np.isclose(p['take_pct'], 5.0)
        takes = [x['params'] for x in fake.orders.values() if x['params'].get('side') == 'SELL']
        assert takes and abs(float(takes[0]['price']) - 100.8) < 0.011
    asyncio.run(go())


def test_real_urovni_limit_past_the_price_goes_at_the_best_price_not_skipped(fake_real):
    """Owner 6.11 13:44 PC (BEAT 12:22 PC): the price moved past the order while real prepared it -> post-only at the best
    price of our side (bid of a long), the take stays at the zone's target; other strategies still skip, in the journal."""
    r, fake = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=10, active_bots=1, strategy='urovni'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='urovni', t=time.time(), hold_min=43200, fixed_take_pct=5.0, take_pct=5.0,
                   limit_price=100.5, limit_s=21600, stop_cap_liq=True, stop_pct=8.0, zlo=95.0, zhi=101.0, atr=0.01,
                   tg=105.0, reprice=True)
        assert not await r.enter('ABCUSDT', 'LONG', 8.0, dec)
        ((cid, it),) = r.state['intents'].items()
        o = fake.orders[cid]['params']
        assert (float(o['price']), o['timeInForce'], o['side']) == (100.0, 'GTX', 'BUY')     # the bid, not 100.5
        assert np.isclose(it['ctx']['decision']['fixed_take_pct'], 5.0)                     # 105 / 100 - 1
        assert not r.store.db.execute("select 1 from events where kind='REAL_SKIP'").fetchall()
    asyncio.run(go())


def test_real_skip_without_reprice_is_in_the_journal(fake_real):
    r, fake = fake_real

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=20, leverage=10, active_bots=1, strategy='wick'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='wick', t=time.time(), limit_price=100.5, limit_s=45, stop_cap_liq=True,
                   stop_pct=8.0, fixed_take_pct=12.0)
        assert not await r.enter('ABCUSDT', 'LONG', 8.0, dec)
        assert not r.state['intents']
        rows = r.store.db.execute("select body from events where kind='REAL_SKIP'").fetchall()
        assert rows and '"code": "LIMIT_WAITING"' in rows[-1][0] and '"strategy": "wick"' in rows[-1][0]
    asyncio.run(go())
