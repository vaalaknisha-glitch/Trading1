"""Owner 8.11 22:50 PC «Лесенка по стакану» (stakan.py, engine.on_book_row / enter_stakan): the per-second deep book alone.
SHORT right under a dense red band that holds while the buying stalls and the book below is empty (LONG mirrored),
«пустой стакан» when the band leaned on melts, stop behind the band, takes by the ladder of the other colour's bands,
WALL_EATEN when our band is eaten. Paper C (1 x 100 USDT, 10x), real only when ticked."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import stakan, engine as engine_mod
from backend.vivaly.config import Settings
from backend.vivaly.deep_book import DTYPE
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'
T0 = 1_762_600_000.0
LOOSE = dict(stakan_k=3.0, stakan_min_usdt=50_000.0, stakan_hold_s=5, stakan_eaten=0.5, stakan_eaten_s=3)   # the mechanics


def row(t, mid, bids=(), asks=(), buy=0.0, sell=0.0):
    """A recorder row: bids / asks = [(price, usdt), ...] (the biggest levels)."""
    r = np.zeros(1, DTYPE)[0]
    r['t'], r['mid'], r['last'] = t, mid, mid
    for side, lv in (('bid', bids), ('ask', asks)):
        bps = np.full(stakan.TOP, np.nan, np.float32)
        usd = np.full(stakan.TOP, np.nan, np.float32)
        for i, (p, u) in enumerate(sorted(lv, key=lambda x: -x[1])[:stakan.TOP]):
            bps[i], usd[i] = (p / mid - 1) * 1e4, u
        r[side + '_bps'], r[side + '_usdt'] = bps, usd
    r['buy_usdt'], r['sell_usdt'] = buy, sell
    return r


def background(mid, n=10, size=10_000.0):
    """Ordinary levels: n on each side, 0.2 % apart, `size` USDT each."""
    bids = [(mid * (1 - 0.002 * (k + 1)), size) for k in range(n)]
    asks = [(mid * (1 + 0.002 * (k + 1)), size) for k in range(n)]
    return bids, asks


def test_settings_account_and_real_choice():
    s = Settings()
    assert s.stakan_on() and not s.stakan_in_auto and s.stakan_stop_max_pct == 2.0
    # owner 10.11 06:15 PC after the paper review: big walls only (5 x the average band, >= 500K, stood 60 s), no empty-book
    # entries, «eaten» only after 10 s under 30 %, round-price option off
    assert (s.stakan_k, s.stakan_min_usdt, s.stakan_hold_s) == (5.0, 500_000.0, 900)   # owner 10.11: old walls only
    assert not s.stakan_empty_entry and not s.stakan_round_only and (s.stakan_eaten, s.stakan_eaten_s) == (0.5, 10)
    a = s.stakan_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('C', 100.0, 10, 5)    # owner 10.11 23:35 PC: 5 x 100 USDT, 10x (15:28: was 10)
    paper = Paper(Store(':memory:'), s)
    assert 'C' in paper.accounts and paper.fixed('C') and paper.since('C') == s.rules_since > 0   # fresh start, no reinvest (10.11 23:35 PC: rules_since)
    paper.reinvest_since = T0
    paper.store.add_trade(dict(account='C', symbol=SYM, side='SHORT', entry=100, exit=101, qty=10, margin=100, leverage=10,
                               pnl=-12.0, pnl_pct=-12.0, opened=T0 + 1, closed=T0 + 2, reason='STOP', fee=0.2))
    assert paper.margin('C') == 100.0 and paper.since('V') == s.rules_since and paper.fixed('V')   # 10.11 23:35 PC: V fixed too
    assert Paper(Store(':memory:'), Settings(rules_since=0)).since('C') is None
    assert 'C' not in Paper(Store(':memory:'), Settings(stakan=False)).accounts
    assert RealSettings(strategy='stakan').strategy == 'stakan'


def test_bands_and_wire():
    k = stakan.key_of(100.0)
    assert stakan.edge(k) <= 100.0 < stakan.edge(k + 1) and np.isclose(stakan.edge(k + 1) / stakan.edge(k), 1.001)
    lo = stakan.edge(stakan.key_of(99.95))                      # two levels inside one 0.1 % band are summed
    r = row(T0, 100.0, bids=[(lo * 1.0002, 1000), (lo * 1.0006, 2000), (99.0, 500)], asks=[(100.3, 700)])
    bids, asks = stakan.bands(r)
    assert bids[stakan.key_of(lo * 1.0004)] == 3000 and bids[stakan.key_of(99.0)] == 500 and asks == {stakan.key_of(100.3): 700}
    sym, back = stakan.unpack(stakan.pack(SYM, r))
    assert sym == SYM and back['mid'] == 100.0 and np.isclose(back['ask_usdt'][0], 700)
    assert stakan.unpack(b'garbage') is None


def warm(live, mid=100.0, n=60, t0=T0):
    """n seconds of an ordinary book (no dense bands): the typical band gets its median."""
    for i in range(n):
        b, a = background(mid)
        assert live.on_row(SYM, row(t0 + i, mid, b, a, buy=100, sell=100), t0 + i) is None
    return t0 + n


def test_short_under_a_red_wall_that_holds_with_an_empty_book_below():
    s = Settings(**LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0
    wall = mid * 1.0008                            # a red band 0.08 % above, 20 x the ordinary band
    sig = None
    for i in range(8):
        b, a = background(mid)
        a.append((wall, 200_000.0))
        sig = live.on_row(SYM, row(t + i, mid, b, a, buy=5000, sell=6000), t + i)
        if i < s.stakan_hold_s:
            assert sig is None                     # the band has not stood stakan_hold_s yet
        elif sig:
            break
    assert i == s.stakan_hold_s and sig and sig['side'] == 'SHORT' and sig['kind'] == 'wall' and sig['symbol'] == SYM
    assert sig['stop'] > wall and 0 < sig['stop_pct'] < 0.4             # just behind the band's far edge
    assert stakan.edge(sig['lean']) <= wall < stakan.edge(sig['lean'] + 1)


def test_no_short_when_a_green_wall_sits_below_or_the_buying_goes_on():
    s = Settings(**LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0
    for i in range(10):
        b, a = background(mid)
        a.append((mid * 1.0008, 200_000.0))
        b.append((mid * 0.997, 200_000.0))         # a dense green band 0.3 % below: not empty
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=200), t + i) is None
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    for i in range(10):
        b, a = background(mid)
        a.append((mid * 1.0008, 200_000.0 - 20_000.0 * i))   # the buyers eat the band while buying > selling
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=50_000, sell=100), t + i) is None


def test_long_over_a_green_band_and_the_stop_cap():
    s = Settings(**LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0
    sig = None
    for i in range(8):
        b, a = background(mid)
        b.append((mid * 0.999, 300_000.0))
        sig = live.on_row(SYM, row(t + i, mid, b, a, buy=3000, sell=2000), t + i)
        if sig:
            break
    assert sig and sig['side'] == 'LONG' and sig['stop'] < mid * 0.999 and sig['stop_pct'] < 0.4
    # a stop further than stakan_stop_max_pct -> no trade (counted as skip_stop)
    s2 = Settings(stakan_stop_max_pct=0.1, **LOOSE)
    live = stakan.Live(Store(':memory:'), s2)
    t = warm(live)
    for i in range(8):
        b, a = background(mid)
        b.append((mid * 0.999, 300_000.0))
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=3000, sell=2000), t + i) is None
    day = list(live.stats)[0]
    assert live.stats[day]['skip_stop'] >= 1 and live.recent[-1]['symbol'] == SYM


def test_empty_book_entry_only_when_switched_on():
    s = Settings(stakan_cooldown_s=0, stakan_empty_entry=True, **LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0
    for i in range(8):                             # a green band under the price, a red one above (so no «wall» long)
        b, a = background(mid)
        b.append((mid * 0.999, 300_000.0))
        a.append((mid * 1.002, 300_000.0))
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=100), t + i) is None
    sig = None
    for i in range(8, 9 + stakan.MELT_S):         # the green band is gone, the price still at it, nothing below
        b, a = background(mid)
        a.append((mid * 1.002, 300_000.0))
        assert sig is None                         # not on a one-second dip: MELT_S seconds running
        sig = live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=100), t + i)
    assert sig and sig['side'] == 'SHORT' and sig['kind'] == 'empty'
    assert sig['stop'] > mid * 1.002               # the stop behind the nearest red band above
    assert sig['lean'] == stakan.key_of(mid * 1.002) and sig['lean_size'] >= 300_000   # ... and that band is the one we lean on


def melt_rows(live, s, t, mid=100.0):
    """A green band under the price, a red one above, then the green one melts: the «пустой стакан» situation."""
    for i in range(8):
        b, a = background(mid)
        b.append((mid * 0.999, 300_000.0))
        a.append((mid * 1.002, 300_000.0))
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=100), t + i) is None
    sig = None
    for i in range(8, 9 + stakan.MELT_S):
        b, a = background(mid)
        a.append((mid * 1.002, 300_000.0))
        sig = sig or live.on_row(SYM, row(t + i, mid, b, a, buy=100, sell=100), t + i)
    return sig


def test_empty_book_entry_is_off_by_default_and_blocked_by_the_cooldown():
    s = Settings(stakan_cooldown_s=0, **LOOSE)                  # owner 10.11: never asked for these entries
    live = stakan.Live(Store(':memory:'), s)
    assert melt_rows(live, s, warm(live)) is None
    s = Settings(stakan_empty_entry=True, **LOOSE)              # on, but a trade just closed on the coin: the pause holds
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    live.closed(SYM, t)
    assert melt_rows(live, s, t) is None                        # (the DOT / ONDO loop of 09.11: 301 re-entries)


def test_cooldown_after_an_exit_blocks_the_wall_entry_too():
    s = Settings(**LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0

    def wall_rows(t0, n=8):
        sig = None
        for i in range(n):
            b, a = background(mid)
            a.append((mid * 1.0008, 200_000.0))
            sig = sig or live.on_row(SYM, row(t0 + i, mid, b, a, buy=5000, sell=6000), t0 + i)
        return sig
    live.closed(SYM, t)                                         # an exit a moment ago
    assert wall_rows(t) is None
    t2 = warm(live, t0=t + s.stakan_cooldown_s)                # the pause over (the typical band warmed again)
    assert wall_rows(t2) is not None                            # the same wall gives the signal


def test_round_only_takes_only_walls_at_a_round_price():
    assert stakan.is_round(stakan.key_of(0.87)) and stakan.is_round(stakan.key_of(9.0)) and stakan.is_round(stakan.key_of(2100.0))
    assert stakan.is_round(stakan.key_of(0.875)) and stakan.is_round(stakan.key_of(2150.0))
    assert not stakan.is_round(stakan.key_of(2131.6)) and not stakan.is_round(stakan.key_of(0.8679))
    s = Settings(stakan_round_only=True, **LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live, mid=2131.0)
    mid = 2131.0
    for i in range(8):
        b, a = background(mid)
        a.append((mid * 1.0008, 200_000.0))                     # 2132.7: not round -> no entry
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=5000, sell=6000), t + i) is None
    live = stakan.Live(Store(':memory:'), s)
    mid = 2098.5
    t = warm(live, mid=mid)
    sig = None
    for i in range(8):
        b, a = background(mid)
        a.append((2100.0, 200_000.0))                           # a wall at the round 2100 -> short under it
        sig = sig or live.on_row(SYM, row(t + i, mid, b, a, buy=5000, sell=6000), t + i)
    assert sig and sig['side'] == 'SHORT' and stakan.is_round(sig['lean'])


def test_manage_stop_behind_a_closer_wall_eaten_wall_and_ladder_take():
    s = Settings(**LOOSE)
    live = stakan.Live(Store(':memory:'), s)
    t = warm(live)
    mid = 100.0
    wall_key = stakan.key_of(mid * 1.0008)
    p = dict(side='SHORT', entry=100.0, stop=100.3, decision=dict(strategy='stakan', lean=wall_key, lean_size=200_000.0))
    # 1. the price falls, a new red band 0.1 % above the price stands 5 s -> the stop moves behind it (tighter)
    acts = []
    for i in range(8):
        m = 99.5
        b, a = background(m)
        a.append((m * 1.001, 200_000.0))
        live.on_row(SYM, row(t + i, m, b, a), t + i)
        acts.append(live.manage(SYM, p, row(t + i, m, b, a), t + i))
    assert acts[-1] and 99.5 < acts[-1]['stop'] < 100.3 and p['st_lean'] == stakan.key_of(99.5 * 1.001)
    # 2. a dense green band below gets passed by 0.1 % -> the take sits on it; a pullback to it closes
    green = 99.0
    for i in range(8, 14):
        m = 99.3
        b, a = background(m)
        b.append((green, 300_000.0))
        live.on_row(SYM, row(t + i, m, b, a), t + i)
        live.manage(SYM, p, row(t + i, m, b, a), t + i)
    assert str(stakan.key_of(green)) in p['st_targets'] and p.get('st_take') is None
    m = 98.85                                      # through the band by more than 0.1 %
    b, a = background(m)
    live.on_row(SYM, row(t + 14, m, b, a), t + 14)
    assert live.manage(SYM, p, row(t + 14, m, b, a), t + 14) is None and p['st_take'] is not None
    m = 99.05                                      # the pullback to the broken band -> take
    b, a = background(m)
    assert live.manage(SYM, p, row(t + 15, m, b, a), t + 15) == dict(close='TAKE_LADDER')
    # 3. our band eaten to under half its biggest size while the price is at it -> out
    p2 = dict(side='SHORT', entry=100.0, stop=100.3, decision=dict(strategy='stakan', lean=wall_key, lean_size=200_000.0))
    b, a = background(100.0)
    a.append((100.0 * 1.0008, 60_000.0))
    for i in range(stakan.MELT_S):
        assert live.manage(SYM, p2, row(t + 16 + i, 100.0, b, a), t + 16 + i) is None
    assert live.manage(SYM, p2, row(t + 16 + stakan.MELT_S, 100.0, b, a), t + 16 + stakan.MELT_S) == dict(close='WALL_EATEN')


def make_engine(s, paper, st, quotes, armed=False, strategy='stakan', entered=None, strategies=None):
    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy, strategies=strategies or []),
                           free_slots=lambda: 1, state=dict(positions={}, intents={}), enter=enter,
                           error=lambda exc: None, save=lambda: None)
    eng = SimpleNamespace(settings=s, paper=paper, stakan=st, emashort=None, wick=None, ladder=None, cascade=None,
                          majors=None, spotopen=None, fundshort=None, urovni=None, urovni_st=None, real=real, errors={},
                          model=None, universe=[SYM], store=paper.store, fade=None, on_fade_row=lambda sym, r, t: None,
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes[SYM]['t']), rings={},
                          BOOK_CLOSE_RU=Engine.BOOK_CLOSE_RU)
    eng.book_close = lambda *a: Engine.book_close(eng, *a)
    eng.book_exit_all = lambda *a: Engine.book_exit_all(eng, *a)
    return eng


def opened(armed=False, strategy='stakan', strategies=None):
    s = Settings()
    st = stakan.Live(Store(':memory:'), s)
    paper = Paper(st.store, s)
    now = T0 + 1000
    quotes = {SYM: dict(bid=99.99, ask=100.01, t=now)}
    entered = []
    eng = make_engine(s, paper, st, quotes, armed=armed, strategy=strategy, entered=entered, strategies=strategies)
    g = dict(symbol=SYM, side='SHORT', price=100.0, stop=100.3, stop_pct=0.3, kind='wall', lean=stakan.key_of(100.08),
             lean_size=200_000.0, t=now)
    asyncio.run(Engine.enter_stakan(eng, g, now))
    return s, eng, paper, now, entered


def test_paper_c_short_at_market_stop_behind_the_band_no_take_and_timer():
    s, eng, paper, now, entered = opened()
    p = paper.positions['C'][SYM]
    assert p['side'] == 'SHORT' and p['stop_pct'] == 0.3 and p['margin'] == 100.0 and p['leverage'] == 10
    assert abs(p['be_trigger'] / p['entry'] - (1 - 0.003)) < 1e-9       # owner 10.11 17:43: break-even at +0.3 %
    d = p['decision']
    assert d['strategy'] == 'stakan' and d['no_take'] and d['hold_min'] == 30 and d['kind'] == 'wall' and d['market']
    assert p.get('take_pct') is None and not p.get('ladder')      # no resting take: the ladder of bands closes at market
    assert entered == [] and eng.stakan.recent[-1]['what'].endswith('вход по рынку (+ C2, C3)')
    # owner 10.11 19:42 PC: the variants open with C — C2 (first approach) and C3 (wall intact) — with the same decision
    for acc in ('C2', 'C3'):
        v = paper.positions[acc][SYM]
        assert v['side'] == 'SHORT' and v['stop_pct'] == 0.3 and v['margin'] == 100.0 and v['decision']['strategy'] == 'stakan'
    # a second signal on the same coin: the trade is already open
    asyncio.run(Engine.enter_stakan(eng, dict(symbol=SYM, side='SHORT', price=100.0, stop=100.3, stop_pct=0.3, kind='wall',
                                              lean=1, lean_size=1.0, t=now), now))
    assert 'сделка уже открыта' in eng.stakan.recent[-1]['what']
    # the stop closes the paper trade on a quote
    closed = paper.tick(SYM, 100.31, 100.33, now + 5)
    assert [c['account'] for c in closed] == ['C', 'C2', 'C3'] and all(c['reason'] == 'STOP' for c in closed)


def test_real_only_when_ticked():
    for strategy, strategies, want in (('stakan', None, 1), ('some', ['stakan'], 1), ('auto', None, 0), ('fundshort', None, 0)):
        s, eng, paper, now, entered = opened(armed=True, strategy=strategy, strategies=strategies)
        assert len(entered) == want, (strategy, strategies)
        if want:
            assert entered[0][1] == 'SHORT' and entered[0][2] == 0.3 and entered[0][3]['strategy'] == 'stakan'


def test_in_real_rules_and_in_auto_only_when_ticked():
    eng = SimpleNamespace(settings=Settings(), stakan=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'stakan' in engine_mod.real_rules(eng)
    assert not engine_mod.real_follows(eng, 'stakan')
    eng.settings = Settings(stakan_in_auto=True)
    assert engine_mod.real_follows(eng, 'stakan')


def test_on_book_row_manages_and_enters(monkeypatch):
    s = Settings()
    st = stakan.Live(Store(':memory:'), s)
    paper = Paper(st.store, s)
    now = T0 + 1000
    quotes = {SYM: dict(bid=99.99, ask=100.01, t=now)}
    eng = make_engine(s, paper, st, quotes)
    eng.enter_stakan = lambda g, now: Engine.enter_stakan(eng, g, now)
    tasks = []
    loop = SimpleNamespace(create_task=lambda coro: (tasks.append(coro), coro.close()))
    monkeypatch.setattr(engine_mod.asyncio, 'get_running_loop', lambda: loop)
    monkeypatch.setattr(st, 'on_row', lambda sym, r, t: dict(symbol=sym, side='SHORT', price=100.0, stop=100.3, stop_pct=0.3,
                                                          kind='wall', lean=1, lean_size=1.0, t=t))
    Engine.on_book_row(eng, stakan.pack(SYM, row(now, 100.0)))
    assert len(tasks) == 1                          # the entry task
    # with an open paper trade: manage -> the stop moves / the trade closes, no new entry
    paper.positions['C'][SYM] = dict(side='SHORT', entry=100.0, stop=100.3, symbol=SYM, account='C', qty=10, margin=100,
                                     leverage=10, opened=now, best=100, worst=100, entry_fee=0.0, funding=0.0,
                                     unrealized=0.0, decision=dict(strategy='stakan', lean=1, lean_size=1.0), be_on=True,
                                     stop_pct=0.3, initial_stop=100.3, last_quote=now)
    monkeypatch.setattr(st, 'manage', lambda sym, p, r, t: dict(stop=100.1))
    Engine.on_book_row(eng, stakan.pack(SYM, row(now + 1, 100.0)))
    assert paper.positions['C'][SYM]['stop'] == 100.1 and paper.positions['C'][SYM]['trailed'] and len(tasks) == 1
    monkeypatch.setattr(st, 'manage', lambda sym, p, r, t: dict(close='TAKE_LADDER'))
    Engine.on_book_row(eng, stakan.pack(SYM, row(now + 2, 100.0)))
    assert SYM not in paper.positions['C'] and st.recent[-1]['what'].startswith('откат')
    Engine.on_book_row(eng, b'not a row')           # ignored


def test_one_exit_for_every_strategy_trail_behind_band_and_flow_slow():
    """Owner 10.11 19:44 PC: every open trade of every strategy on a coin with the book feed gets the same exit — the stop
    follows the nearest dense band of our side (stood book_exit_hold_s, only tighter) and, once at break-even, the trade
    closes when the flow in our direction slows (FLOW_SLOW). Here a long of paper account A (not a book rule)."""
    s = Settings(**LOOSE, book_exit_hold_s=5)
    st = stakan.Live(Store(':memory:'), s)
    paper = Paper(st.store, s)
    now = warm(st, mid=100.0)                                   # the typical bands need 30 samples
    quotes = {SYM: dict(bid=99.99, ask=100.01, t=now)}
    eng = make_engine(s, paper, st, quotes, entered=[])
    p = paper.open('A', SYM, 'LONG', 99.99, 100.01, 1.5, now, dict(strategy='urovni'))
    e = p['entry']
    stop0 = p['stop']
    # 1. a green band 0.15 % under the price, 200K (>= 3 x the 10K background), stands 5 s -> the stop moves behind it
    for i in range(0, 8):
        b, a = background(e)
        b = b + [(e * 0.9985, 200_000.0)]
        r = row(now + i, e, b, a, buy=50, sell=50)
        st.on_row(SYM, r, now + i)
        act = stakan.manage_any(st, SYM, p, r, now + i)
        if act:
            break
    assert act and act.get('stop') is not None and act['stop'] > stop0 and act['stop'] < e * 0.9985 and i >= 5
    p['stop'], p['trailed'] = act['stop'], True
    # 2. +0.4 %: paper puts the stop to break-even; strong buying for 2 minutes, then it dries up -> FLOW_SLOW
    paper.tick(SYM, e * 1.004, e * 1.0041, now + 10)
    assert p['be_on'] and s.be_delay_s == 0                      # owner 11.11 01:08: break-even at once, from the first second
    assert s.flow_exit_delay_s == 300                            # the flow exit not before the 5th minute (owner 10.11 21:12)
    for i in range(10, 70):
        b, a = background(e * 1.004)
        r = row(now + i, e * 1.004, b, a, buy=5, sell=5)
        st.on_row(SYM, r, now + i)
        assert stakan.manage_any(st, SYM, p, r, now + i) is None   # a dead flow in the first minutes: no FLOW_SLOW yet
    now += s.flow_exit_delay_s
    for i in range(10, 140):
        b, a = background(e * 1.004)
        r = row(now + i, e * 1.004, b, a, buy=500, sell=10)
        st.on_row(SYM, r, now + i)
        assert stakan.manage_any(st, SYM, p, r, now + i) is None or i < 70
    for i in range(140, 230):
        b, a = background(e * 1.004)
        r = row(now + i, e * 1.004, b, a, buy=5, sell=5)
        st.on_row(SYM, r, now + i)
        act = stakan.manage_any(st, SYM, p, r, now + i)
        if act:
            break
    assert act == dict(close='FLOW_SLOW')
    # the same through the engine's loop over all accounts: paper A closes at the bid, the event has the reason
    eng.feed.quotes[SYM] = dict(bid=e * 1.0039, ask=e * 1.0041, t=now + i)
    Engine.book_exit_all(eng, st, SYM, r, now + i)
    assert SYM not in paper.positions['A']
    assert '"reason": "FLOW_SLOW"' in paper.store.db.execute("SELECT body FROM trades").fetchone()[0]
    # book rules (C, R) are not touched here, and book_exit=False switches the loop off
    assert Settings().book_exit and Settings().book_exit_slow == 0.5 and Settings().book_exit_hold_s == 60


def test_variants_c2_first_approach_only_c3_intact_wall_only():
    """Owner 10.11 19:42 PC: C2 takes only the first approach to a wall, C3 only a wall still >= 80 % of its biggest size."""
    s = Settings()
    assert s.stakan_variants and s.stakan_intact == 0.8
    assert [a.name for a in s.stakan_variant_accounts()] == ['C2', 'C3']
    st = stakan.Live(Store(':memory:'), s)
    paper = Paper(st.store, s)
    assert paper.fixed('C2') and paper.fixed('C3') and paper.since('C2') == s.rules_since
    now = T0 + 1000
    eng = make_engine(s, paper, st, {SYM: dict(bid=99.99, ask=100.01, t=now)}, entered=[])
    g = dict(symbol=SYM, side='SHORT', price=100.0, stop=100.3, stop_pct=0.3, kind='wall', lean=stakan.key_of(100.08),
             lean_size=200_000.0, t=now, n_appr=2, intact=0.5)           # a repeat approach to a half-eaten wall
    asyncio.run(Engine.enter_stakan(eng, g, now))
    assert SYM in paper.positions['C'] and SYM not in paper.positions['C2'] and SYM not in paper.positions['C3']
    assert eng.stakan.recent[-1]['what'].endswith('вход по рынку')
    assert paper.positions['C'][SYM]['decision']['n_appr'] == 2 and paper.positions['C'][SYM]['decision']['intact'] == 0.5
    # another coin: first approach but the wall is 70 % → C2 only; third coin: second approach, whole wall → C3 only
    for sym, n, w, want in (('DEFUSDT', 1, 0.7, 'C2'), ('GHIUSDT', 3, 0.95, 'C3')):
        eng.feed.quotes[sym] = dict(bid=99.99, ask=100.01, t=now)
        asyncio.run(Engine.enter_stakan(eng, dict(g, symbol=sym, n_appr=n, intact=w), now))
        assert sym in paper.positions['C'] and sym in paper.positions[want]
        assert eng.stakan.recent[-1]['what'].endswith(f'вход по рынку (+ {want})')
    # without the variants there are no such accounts and C trades alone
    assert 'C2' not in Paper(Store(':memory:'), Settings(stakan_variants=False)).accounts
