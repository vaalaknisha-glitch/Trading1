"""Owner 10.11 14:32 PC «Возврат после съедания стены» (stakan_fade.py, engine.on_fade_row / enter_fade): a wall >= 1M
beside the price, stood 60 s, EATEN by market orders -> a trade AGAINST the break (red eaten -> short, green -> long),
stop 1.5 %, no take, timer 15 min. Paper R: 5 x 100 USDT, 10x, the margin fixed. Real only when ticked."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import stakan, stakan_fade, engine as engine_mod
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings
from tests.test_vivaly_stakan import row, background, make_engine, SYM, T0

LOOSE = dict(fade_k=3.0, fade_min_usdt=50_000.0, fade_hold_s=5, fade_confirm_s=2, fade_cooldown_s=30)   # the mechanics
EAT = lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 1.0025, 150_000.0, 100.0)   # buyers eat the red wall


def test_settings_account_r_fixed_margin_and_real_choice():
    s = Settings()
    assert s.fade_on() and not s.fade_in_auto
    assert (s.fade_k, s.fade_min_usdt, s.fade_near_pct, s.fade_hold_s) == (5.0, 1_000_000.0, 0.5, 60)
    assert (s.fade_drop, s.fade_confirm_s, s.fade_flow) == (0.3, 3, 0.7)             # the event of the 10.11 study
    assert (s.fade_stop_pct, s.fade_hold_min, s.fade_cooldown_s, s.fade_max_stood_min) == (1.5, 15, 600, 15)
    a = s.fade_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('R', 100.0, 10, 5)    # owner: 5 x 100 USDT, 10x
    assert s.fade_stop(10) == 1.5 and s.fade_stop(100) < 1.5                          # never beyond the liquidation
    paper = Paper(Store(':memory:'), s)
    assert 'R' in paper.accounts and 'R' not in Paper(Store(':memory:'), Settings(fade=False)).accounts
    # the margin is the same every time, whatever the earlier results (no reinvest on R)
    paper.reinvest_since = T0
    paper.store.add_trade(dict(account='R', symbol=SYM, side='SHORT', entry=100, exit=101, qty=10, margin=100, leverage=10,
                               pnl=-12.0, pnl_pct=-12.0, opened=T0 + 1, closed=T0 + 2, reason='STOP', fee=0.2))
    assert paper.margin('R') == 100.0
    assert RealSettings(strategy='stakan_fade').strategy == 'stakan_fade'


def warm(live, mid=100.0, n=60, t0=T0):
    for i in range(n):
        b, a = background(mid)
        assert live.on_row(SYM, row(t0 + i, mid, b, a, buy=100, sell=100), t0 + i) is None
    return t0 + n


def wall_then(live, t, mid, side, stood, after, n_after=6):
    """A wall of `side` ('a' red above / 'b' green below) stands `stood` s, then `after(i)` -> (size, mid, buy, sell)."""
    price = mid * 1.002 if side == 'a' else mid * 0.998
    for i in range(stood):
        b, a = background(mid)
        (a if side == 'a' else b).append((price, 400_000.0))
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=100), t + i) is None
    sig = None
    for j in range(n_after):
        size, m, buy, sell = after(j)
        b, a = background(m)
        if size > 0:
            (a if side == 'a' else b).append((price, size))
        sig = sig or live.on_row(SYM, row(t + stood + j, m, b, a, buy=buy, sell=sell), t + stood + j)
    return sig, price


def test_red_wall_eaten_by_buyers_gives_a_short_against_the_break():
    s = Settings(**LOOSE)
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    # the buyers hit the wall: 150K / s of market buys, the price goes through the band, the wall melts to nothing
    sig, price = wall_then(live, t, 100.0, 'a', 8, lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 1.0025, 150_000.0, 100.0))
    assert sig and sig['side'] == 'SHORT' and sig['symbol'] == SYM and sig['stop_pct'] == s.fade_stop_pct
    assert 400_000 <= sig['wall_size'] <= 420_000 and sig['stood_s'] >= s.fade_hold_s and sig['flow_ratio'] >= s.fade_flow
    assert np.isclose(sig['wall_price'], stakan.edge(sig['wall']))
    day = list(live.stats)[0]
    assert live.stats[day] == dict(wall_gone=1, eaten=1, signal=1)


def test_green_wall_eaten_by_sellers_gives_a_long():
    s = Settings(**LOOSE)
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    sig, price = wall_then(live, t, 100.0, 'b', 8, lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 0.9975, 100.0, 150_000.0))
    assert sig and sig['side'] == 'LONG' and sig['flow_ratio'] >= s.fade_flow


def test_pulled_wall_young_wall_and_far_wall_give_nothing():
    s = Settings(**LOOSE)
    # 1. pulled: the wall vanishes with no market flow and the price never reached it (185 such walls = random)
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    sig, _ = wall_then(live, t, 100.0, 'a', 8, lambda j: (0.0, 100.0, 100.0, 100.0))
    assert sig is None
    day = list(live.stats)[0]
    assert live.stats[day] == dict(wall_gone=1)
    # 2. eaten, but the wall stood less than fade_hold_s
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    sig, _ = wall_then(live, t, 100.0, 'a', 2, lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 1.0025, 150_000.0, 100.0))
    assert sig is None and not live.stats                    # a young wall is dropped without being counted
    # 3. a wall further than fade_near_pct from the price is not tracked at all
    live = stakan_fade.Live(Store(':memory:'), Settings(fade_near_pct=0.1, **LOOSE))
    t = warm(live)
    sig, _ = wall_then(live, t, 100.0, 'a', 8, lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 1.0025, 150_000.0, 100.0))
    assert sig is None and not live.stats


def test_cooldown_after_a_signal_and_after_an_exit():
    s = Settings(**LOOSE)
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    eat = lambda j: (400_000.0 * max(0.0, 1 - 0.5 * j), 100.0 * 1.0025, 150_000.0, 100.0)
    sig, _ = wall_then(live, t, 100.0, 'a', 8, eat)
    assert sig
    t2 = t + 14
    sig2, _ = wall_then(live, t2, 100.0, 'a', 8, eat)          # the next wall right away: the pause after the signal
    assert sig2 is None and live.stats[list(live.stats)[0]]['cool'] == 1
    t3 = t2 + 14 + s.fade_cooldown_s
    live.closed(SYM, t3 - 1)                                    # ... and an exit a moment ago restarts the pause
    sig3, _ = wall_then(live, t3, 100.0, 'a', 8, eat)
    assert sig3 is None
    t4 = t3 + 14 + s.fade_cooldown_s
    sig4, _ = wall_then(live, t4, 100.0, 'a', 8, eat)
    assert sig4 is not None


def opened(armed=False, strategy='stakan_fade', strategies=None, side='SHORT'):
    s = Settings()
    fd = stakan_fade.Live(Store(':memory:'), s)
    paper = Paper(fd.store, s)
    now = T0 + 1000
    quotes = {SYM: dict(bid=99.99, ask=100.01, t=now)}
    entered = []
    eng = make_engine(s, paper, None, quotes, armed=armed, strategy=strategy, entered=entered, strategies=strategies)
    eng.fade = fd
    g = dict(symbol=SYM, side=side, price=100.0, stop_pct=1.5, wall=stakan.key_of(100.2), wall_price=100.2,
             wall_size=1_500_000, stood_s=90, flow_ratio=1.1, t=now)
    asyncio.run(Engine.enter_fade(eng, g, now))
    return s, eng, paper, now, entered


def test_paper_r_at_market_stop_1_5_no_take_timer_15_and_fixed_100():
    s, eng, paper, now, entered = opened()
    p = paper.positions['R'][SYM]
    assert p['side'] == 'SHORT' and p['stop_pct'] == 1.5 and p['margin'] == 100.0 and p['leverage'] == 10
    assert abs(p['be_trigger'] / p['entry'] - (1 - 0.0075)) < 1e-9      # owner 11.11: stop 1.5 % -> break-even at half of it, +0.75 %
    d = p['decision']
    assert d['strategy'] == 'stakan_fade' and d['no_take'] and d['hold_min'] == 15 and d['market'] and d['wall_size'] == 1_500_000
    assert p.get('take_pct') is None and entered == [] and eng.fade.recent[-1]['what'].endswith('вход по рынку')
    # a second signal on the same coin: already open; a long gets its break-even trigger +0.3 % above the entry
    asyncio.run(Engine.enter_fade(eng, dict(symbol=SYM, side='SHORT', price=100.0, stop_pct=1.5, wall=1, wall_price=1.0,
                                            wall_size=1, stood_s=1, flow_ratio=1.0, t=now), now))
    assert 'сделка уже открыта' in eng.fade.recent[-1]['what']
    closed = paper.tick(SYM, 101.6, 101.62, now + 5)
    assert len(closed) == 1 and closed[0]['reason'] == 'STOP'
    s, eng, paper, now, entered = opened(side='LONG')
    p = paper.positions['R'][SYM]
    assert abs(p['be_trigger'] / p['entry'] - 1.0075) < 1e-9


def test_break_even_then_flow_slowdown_closes_in_plus():
    """Owner 10.11 17:43 PC: +0.3 % -> stop to break-even (paper's jump); then the buys (our side of a long) over 60 s fall
    below fade_slow_exit of their peak since the entry while the price is still in plus -> FLOW_SLOW at the bid."""
    s, eng, paper, now, entered = opened(side='LONG')
    p = paper.positions['R'][SYM]
    live = eng.fade
    e = p['entry']
    assert live.manage(SYM, p, row(now, e, *background(e), buy=500, sell=10), now) is None    # younger than 60 s: no peak yet
    paper.tick(SYM, e * 1.008, e * 1.0081, now + 5)                                            # +0.8 % at second 5 (stop 1.5 % -> trigger +0.75 %, owner 11.11): the jump at once
    assert p['be_on'] and s.be_delay_s == 0 and s.flow_exit_delay_s == 300                     # owner 11.11 01:08 PC
    now += s.flow_exit_delay_s                                                                 # the flow exit waits 5 minutes
    paper.tick(SYM, e * 1.008, e * 1.0081, now + 5)                                            # +0.8 %: break-even jumps
    assert p['be_on'] and p['stop'] > e
    for i in range(1, 121):                                                                    # strong buying for 2 minutes
        b, a = background(e * 1.008)
        live.on_row(SYM, row(now + i, e * 1.008, b, a, buy=500, sell=10), now + i)
        assert live.manage(SYM, p, row(now + i, e * 1.008, b, a, buy=500, sell=10), now + i) is None
    assert p['fl_peak'] >= 500 * 55
    for i in range(121, 200):                                                                  # the buying dries up, price still +0.4 %
        b, a = background(e * 1.008)
        live.on_row(SYM, row(now + i, e * 1.008, b, a, buy=5, sell=5), now + i)
        act = live.manage(SYM, p, row(now + i, e * 1.008, b, a, buy=5, sell=5), now + i)
        if act:
            break
    assert act == dict(close='FLOW_SLOW') and i < 190
    # the same row through the engine closes paper R at the bid, counts and notes it
    eng.feed.quotes[SYM] = dict(bid=e * 1.0039, ask=e * 1.0041, t=now + i)
    Engine.on_fade_row(eng, SYM, row(now + i, e * 1.008, b, a, buy=5, sell=5), now + i)
    assert SYM not in paper.positions['R'] and 'перестали разъедать' in live.recent[-1]['what']
    assert '"reason": "FLOW_SLOW"' in paper.store.db.execute("SELECT body FROM trades").fetchone()[0]
    # without break-even (price never +0.3 %) the slowdown never closes
    s2 = Settings(be_price_pct=0.0)
    # owner 11.11 16:03 PC: a near stop (< be_near_stop_pct) -> the trigger is be_stop_share of the stop, a far one -> be_price_pct
    assert s2.be_dist(0.015) == 0.015 * s2.be_r() and np.isclose(Settings().be_dist(0.015), 0.0075) and np.isclose(Settings().be_dist(0.001), 0.003)
    assert np.isclose(Settings().be_dist(0.01), 0.005) and np.isclose(Settings().be_dist(0.08), 0.003) and np.isclose(Settings().be_dist(0.03), 0.003)
    assert np.isclose(Settings().be_dist(0.004), 0.003)                       # stop 0.4 %: half of it is below 0.3 % -> 0.3 % stays
    assert np.isclose(Settings(be_stop_share=0).be_dist(0.01), 0.003)         # 0 = the old rule: +0.3 % for everyone.003   # +1R of «Скальп 15» is never nearer


def test_real_only_when_ticked():
    for strategy, strategies, want in (('stakan_fade', None, 1), ('some', ['stakan_fade'], 1), ('auto', None, 0), ('stakan', None, 0)):
        s, eng, paper, now, entered = opened(armed=True, strategy=strategy, strategies=strategies)
        assert len(entered) == want, (strategy, strategies)
        if want:
            assert entered[0][1] == 'SHORT' and entered[0][2] == 1.5 and entered[0][3]['strategy'] == 'stakan_fade'


def test_in_real_rules_and_in_auto_only_when_ticked():
    eng = SimpleNamespace(settings=Settings(), stakan=None, fade=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'stakan_fade' in engine_mod.real_rules(eng) and 'stakan' not in engine_mod.real_rules(eng)
    assert not engine_mod.real_follows(eng, 'stakan_fade')
    eng.settings = Settings(fade_in_auto=True)
    assert engine_mod.real_follows(eng, 'stakan_fade')


def test_on_book_row_feeds_the_rule_even_with_lesenka_off_and_pauses_after_an_exit(monkeypatch):
    s = Settings(stakan=False)
    fd = stakan_fade.Live(Store(':memory:'), s)
    paper = Paper(fd.store, s)
    now = T0 + 1000
    quotes = {SYM: dict(bid=99.99, ask=100.01, t=now)}
    eng = make_engine(s, paper, None, quotes)
    eng.fade = fd
    eng.on_fade_row = lambda sym, r, t: Engine.on_fade_row(eng, sym, r, t)
    eng.enter_fade = lambda g, t: Engine.enter_fade(eng, g, t)
    tasks = []
    loop = SimpleNamespace(create_task=lambda coro: (tasks.append(coro), coro.close()))
    monkeypatch.setattr(engine_mod.asyncio, 'get_running_loop', lambda: loop)
    monkeypatch.setattr(fd, 'on_row', lambda sym, r, t: dict(symbol=sym, side='SHORT', price=100.0, stop_pct=1.5, wall=1,
                                                          wall_price=1.0, wall_size=1, stood_s=1, flow_ratio=1.0, t=t))
    Engine.on_book_row(eng, stakan.pack(SYM, row(now, 100.0)))
    assert len(tasks) == 1 and eng.stakan is None
    paper.positions['R'][SYM] = dict(side='SHORT', decision=dict(strategy='stakan_fade'))
    Engine.on_book_row(eng, stakan.pack(SYM, row(now + 1, 100.0)))
    assert len(tasks) == 1                          # open: no second entry
    del paper.positions['R'][SYM]
    Engine.on_book_row(eng, stakan.pack(SYM, row(now + 2, 100.0)))
    assert len(tasks) == 2                          # (on_row is mocked, so the signal returns; the pause lives in Live.signal)
    Engine.on_book_row(eng, b'not a row')


def test_old_wall_eaten_gives_no_entry_but_is_counted():
    """Owner 10.11 15:27 PC: a wall that stood longer than fade_max_stood_min is real support; its break is not faded."""
    s = Settings(fade_max_stood_min=1, **LOOSE)
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    sig, _ = wall_then(live, t, 100.0, 'a', 70, EAT)                   # stood 70 s > 1 min
    assert sig is None
    day = list(live.stats)[0]
    assert live.stats[day] == dict(wall_gone=1, eaten=1, old=1) and 'стояла' in live.recent[-1]['what']
    s = Settings(fade_max_stood_min=0, **LOOSE)                         # 0 = any age
    live = stakan_fade.Live(Store(':memory:'), s)
    t = warm(live)
    sig, _ = wall_then(live, t, 100.0, 'a', 70, EAT)
    assert sig is not None and live.status()['max_stood_min'] == 0
