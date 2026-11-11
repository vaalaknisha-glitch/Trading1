"""Owner 7.11 17:41 PC «Шорт над EMA100 4ч» (ema_short.py, engine.minute_emashort / enter_emashort): a 5-minute close
>= 3 % above the live 4h EMA 100, the first since the last touch, a calm last hour -> SHORT at market on paper E
(10 x 100 USDT, 10x), stop 9 % (before the liquidation), take 5 % (paper: 0.05 % through), real only when ticked.
Owner 11.11 15:25 PC: back after the removal of 10.11 (#329) as a rule account of the standard (5 x 100 USDT, 10x, fixed)."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.vivaly import ema_short, engine as engine_mod
from backend.vivaly.bars import C, COLS
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'
T0 = 1_700_006_400 // ema_short.TF * ema_short.TF     # a 4h boundary


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.ema_on() and not s.ema_in_auto and s.ema_n == 100 and s.ema_dev_pct == 3.0 and s.ema_vol_ratio_max == 1.35
    a = s.ema_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('E', 100.0, 10, 5)      # 11.11: the rule standard 5 x 100, 10x
    assert 8.5 < s.ema_stop(10) < 9.0 and s.ema_stop(1) == 9.0                          # 9 %, never beyond liquidation
    assert 'E' in Paper(Store(':memory:'), s).accounts
    assert 'E' not in Paper(Store(':memory:'), Settings(emashort=False)).accounts
    assert RealSettings(strategy='emashort').strategy == 'emashort'


def test_ema_closed_is_the_charts_ema():
    x = np.cumsum(np.random.default_rng(1).normal(0, 1, 500)) + 100
    assert np.allclose(ema_short.ema_closed(x, 100), pd.Series(x).ewm(span=100, adjust=False).mean().values)


def minutes(prices, lows=None, start=None, q=1.0):
    start = T0 + 200 * ema_short.TF if start is None else start
    t = start + 60 * np.arange(len(prices))
    x = np.full((len(prices), len(COLS)), np.nan)
    x[:, C['close']] = prices
    x[:, C['low']] = prices if lows is None else lows
    x[:, C['quote_volume']] = q
    return t, x


def live(s=None, n_k=200, ring=None):
    s = s or Settings()
    e = ema_short.Live(Store(':memory:'), s)
    kl = [[(T0 + k * ema_short.TF) * 1000, 100, 100, 100, 100] for k in range(n_k)]
    t, x = ring if ring is not None else minutes(np.full(2 * 1440, 100.0))
    e.load(SYM, kl, t, x, C['close'], C['low'])
    return e, t, x


def feed(e, t, x):
    out = []
    for i in range(len(t)):
        g = e.step(SYM, int(t[i]), float(x[i, C['low']]), float(x[i, C['close']]))
        if g:
            out.append(g)
    return out


def test_signal_once_per_excursion_and_again_after_a_touch():
    e, t, x = live()
    start = int(t[-1]) + 60
    # 3.5 % above: one signal at the first 5-minute close, none while the price stays above
    p = np.r_[np.full(60, 103.5), np.full(10, 99.0), np.full(60, 104.0)]
    t2, x2 = minutes(p, start=start)
    sig = feed(e, t2, x2)
    assert len(sig) == 2
    assert sig[0]['t'] == start and sig[0]['dev'] >= 3 and sig[0]['close'] == 103.5
    assert sig[1]['t'] == start + 70 * 60                         # after the touch (low 99 <= EMA) the next excursion
    # 2.9 % above: no signal
    e, t, x = live()
    t3, x3 = minutes(np.full(60, 102.9), start=int(t[-1]) + 60)
    assert feed(e, t3, x3) == []


def test_needs_more_than_ema_n_closed_bars():
    e, t, x = live(n_k=50)
    t2, x2 = minutes(np.full(30, 104.0), start=int(t[-1]) + 60)
    assert feed(e, t2, x2) == []


def test_load_replays_the_ring_a_signal_already_given_is_not_repeated():
    ring = minutes(np.r_[np.full(1440, 100.0), np.full(1440, 104.0)])  # the excursion started inside the ring
    e, t, x = live(ring=ring)
    assert not e.coins[SYM].armed
    t2, x2 = minutes(np.full(30, 104.5), start=int(t[-1]) + 60)
    assert feed(e, t2, x2) == []


def test_ema_moves_at_each_4h_close():
    e, t, x = live()
    cs = e.coins[SYM]
    before, nb = cs.ema, cs.nbars
    start = int(t[-1]) + 60
    left = (ema_short.TF - start % ema_short.TF) // 60     # minutes to the next 4h close
    t2, x2 = minutes(np.full(left, 102.0), start=start)
    feed(e, t2, x2)
    a = 2 / 101
    assert cs.nbars == nb + 1 and np.isclose(cs.ema, before + a * (102.0 - before))


def test_vol_ratio_last_hour_vs_14_days():
    t, x = minutes(np.full(15 * 1440, 100.0), q=10.0)
    x[-60:, C['quote_volume']] = 20.0
    r = ema_short.vol_ratio(t, x, int(t[-1]), C['quote_volume'])
    avg = (10.0 * (14 * 1440 - 60) + 20.0 * 60) / (14 * 1440) * 60
    assert np.isclose(r, 20.0 * 60 / avg)


def make_engine(s, paper, e, quotes, armed=False, strategy='emashort', entered=None, strategies=None):
    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy, strategies=strategies or []),
                           free_slots=lambda: 1, state=dict(positions={}, intents={}), enter=enter,
                           error=lambda exc: None, save=lambda: None)
    return SimpleNamespace(settings=s, paper=paper, emashort=e, wick=None, ladder=None, cascade=None, majors=None,
                           spotopen=None, fundshort=None, urovni=None, urovni_st=None, real=real, errors={}, model=None,
                           universe=[SYM], feed=SimpleNamespace(quotes=quotes, now=lambda: quotes[SYM]['t']), rings={})


def opened(armed=False, strategy='emashort', strategies=None, entered=None):
    s = Settings()
    e = ema_short.Live(Store(':memory:'), s)
    paper = Paper(e.store, s)
    now = T0 + 300 * ema_short.TF
    quotes = {SYM: dict(bid=103.5, ask=103.52, t=now)}
    entered = [] if entered is None else entered
    eng = make_engine(s, paper, e, quotes, armed=armed, strategy=strategy, entered=entered, strategies=strategies)
    g = dict(symbol=SYM, t=now - 65, close=103.5, ema=100.0, dev=3.5, vr=0.9)
    asyncio.run(Engine.enter_emashort(eng, g, now))
    return s, eng, paper, now, entered


def test_paper_e_short_at_market_take_through_and_stop():
    s, eng, paper, now, entered = opened()
    p = paper.positions['E'][SYM]
    assert p['side'] == 'SHORT' and not p.get('pending') and not eng.errors and entered == []    # real is off
    assert np.isclose(p['margin'], 100.0) and p['leverage'] == 10 and np.isclose(p['stop_pct'], s.ema_stop(10))
    d = p['decision']
    assert d['strategy'] == 'emashort' and d['stop_cap_liq'] and d['fixed_take_pct'] == 5.0 and d['hold_min'] == 43200
    entry = p['entry']
    tp = entry * 0.95
    assert paper.tick(SYM, tp * 0.9994, tp * 0.9996, now + 60) == []          # 0.04 % through: not yet
    closed = paper.tick(SYM, tp * 0.9993, tp * 0.9994, now + 120)              # 0.06 % through: the take
    assert closed and closed[0]['reason'] == 'TAKE' and SYM not in paper.positions['E']
    # the stop: a new trade, the price runs up
    eng.feed.quotes[SYM] = dict(bid=103.5, ask=103.52, t=now + 300)
    asyncio.run(Engine.enter_emashort(eng, dict(symbol=SYM, t=now, close=103.5, ema=100.0, dev=3.5, vr=0.9), now + 300))
    p = paper.positions['E'][SYM]
    closed = paper.tick(SYM, p['stop'] * 1.001, p['stop'] * 1.002, now + 400)
    assert closed and closed[0]['reason'] in ('STOP', 'EXCHANGE_EXIT', 'LIQUIDATION') and closed[0]['pnl'] < 0


def test_five_trades_at_once():
    s, eng, paper, now, _ = opened()
    assert paper.can_open('E', 'XYZUSDT', 8, now) is None
    for k in range(4):
        paper.open('E', f'C{k}USDT', 'SHORT', 10, 10.01, 8, now, dict(target='scalp15', strategy='emashort', market=True))
    assert paper.can_open('E', 'XYZUSDT', 8, now) == 'max positions'


def test_real_only_when_ticked():
    for strategy, strategies, want in (('emashort', None, 1), ('some', ['emashort'], 1), ('auto', None, 0),
                                       ('urovni', None, 0)):
        entered = []
        opened(armed=True, strategy=strategy, strategies=strategies, entered=entered)
        assert len(entered) == want, strategy
        if want:
            sym, side, stop, d = entered[0]
            assert side == 'SHORT' and stop == 9.0 and d['stop_cap_liq'] and d['fixed_take_pct'] == 5.0


def test_in_real_rules():
    s = Settings()
    eng = SimpleNamespace(settings=s, emashort=object(), wick=None, ladder=None, cascade=None, spotopen=None, majors=None,
                          fundshort=None, urovni=None, urovni_st=None)
    assert 'emashort' in engine_mod.real_rules(eng)


def test_minute_hook_skips_calm_check_and_coins_outside_the_list():
    s = Settings()
    e, t, x = live(s)
    paper = Paper(e.store, s)
    calls = []
    start = int(t[-1]) + 60
    t2, x2 = minutes(np.full(5, 104.0), start=start, q=1.0)
    tt, xx = np.r_[t, t2], np.r_[x, x2]
    xx[-60:, C['quote_volume']] = 100.0                                         # a volume spike in the last hour
    now = int(tt[-1]) + 61
    quotes = {SYM: dict(bid=104.0, ask=104.02, t=now)}
    eng = make_engine(s, paper, e, quotes)
    eng.rings = {SYM: SimpleNamespace(peek=lambda: (tt, xx))}
    eng.enter_emashort = lambda g, now: calls.append(g)

    async def run():
        for i in range(len(t2)):
            Engine.minute_emashort(eng, SYM, int(t2[i]), x2[i], eng.rings[SYM], now)
    asyncio.run(run())
    assert calls == [] and e.stats and list(e.stats.values())[0].get('skip_vol') == 1


def test_stake_is_fixed_no_reinvest():
    """Owner 10.11 23:35 PC (#330) / 11.11: E is a rule account of the standard — the same 100 USDT each trade, no reinvest."""
    s, eng, paper, now, _ = opened()
    paper.reinvest_since = now - 3600                                               # the bot runs with reinvest on
    assert paper.fixed('E') and paper.start('E') is None
    p = paper.positions['E'][SYM]
    assert np.isclose(p['margin'], 100.0)
    closed = paper.tick(SYM, p['entry'] * 0.94, p['entry'] * 0.9401, now + 60)    # the take: about +50 USDT at 10x
    assert closed and closed[0]['pnl'] > 40
    eng.feed.quotes[SYM] = dict(bid=103.5, ask=103.52, t=now + 300)
    asyncio.run(Engine.enter_emashort(eng, dict(symbol=SYM, t=now, close=103.5, ema=100.0, dev=3.5, vr=0.9), now + 300))
    assert np.isclose(paper.positions['E'][SYM]['margin'], 100.0, atol=0.01)        # 100 again, not 100 + the result
