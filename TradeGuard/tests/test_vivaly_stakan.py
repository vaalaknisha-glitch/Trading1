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
    assert s.stakan_on() and not s.stakan_in_auto and s.stakan_k == 3.0 and s.stakan_stop_max_pct == 2.0
    a = s.stakan_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('C', 100.0, 10, 1)     # owner 8.11: 1 x 100 USDT, 10x
    assert 'C' in Paper(Store(':memory:'), s).accounts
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
    s = Settings()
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
    s = Settings()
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
    s = Settings()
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
    s2 = Settings(stakan_stop_max_pct=0.1)
    live = stakan.Live(Store(':memory:'), s2)
    t = warm(live)
    for i in range(8):
        b, a = background(mid)
        b.append((mid * 0.999, 300_000.0))
        assert live.on_row(SYM, row(t + i, mid, b, a, buy=3000, sell=2000), t + i) is None
    day = list(live.stats)[0]
    assert live.stats[day]['skip_stop'] >= 1 and live.recent[-1]['symbol'] == SYM


def test_empty_book_entry_when_the_support_melts():
    s = Settings(stakan_cooldown_s=0)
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


def test_manage_stop_behind_a_closer_wall_eaten_wall_and_ladder_take():
    s = Settings()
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
    return SimpleNamespace(settings=s, paper=paper, stakan=st, emashort=None, wick=None, ladder=None, cascade=None,
                           majors=None, spotopen=None, fundshort=None, urovni=None, urovni_st=None, real=real, errors={},
                           model=None, universe=[SYM], store=paper.store,
                           feed=SimpleNamespace(quotes=quotes, now=lambda: quotes[SYM]['t']), rings={})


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
    assert p['side'] == 'SHORT' and p['stop_pct'] == 0.3 and p['be_trigger'] == 0 and p['margin'] == 100.0 and p['leverage'] == 10
    d = p['decision']
    assert d['strategy'] == 'stakan' and d['no_take'] and d['hold_min'] == 30 and d['kind'] == 'wall' and d['market']
    assert p.get('take_pct') is None and not p.get('ladder')      # no resting take: the ladder of bands closes at market
    assert entered == [] and eng.stakan.recent[-1]['what'].endswith('вход по рынку')
    # a second signal on the same coin: the trade is already open
    asyncio.run(Engine.enter_stakan(eng, dict(symbol=SYM, side='SHORT', price=100.0, stop=100.3, stop_pct=0.3, kind='wall',
                                              lean=1, lean_size=1.0, t=now), now))
    assert 'сделка уже открыта' in eng.stakan.recent[-1]['what']
    # the stop closes the paper trade on a quote
    closed = paper.tick(SYM, 100.31, 100.33, now + 5)
    assert len(closed) == 1 and closed[0]['reason'] == 'STOP'


def test_real_only_when_ticked():
    for strategy, strategies, want in (('stakan', None, 1), ('some', ['stakan'], 1), ('auto', None, 0), ('emashort', None, 0)):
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
