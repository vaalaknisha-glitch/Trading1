"""Owner 5.11 «Шпильки + фильтр» (spot.py, wick.py): only coins with Binance spot; the order is not placed / withdrawn
once spot falls wick_depth_pct - wick_spot_gap_pct % (6 %) below its close of the reference minute. Paper W and real alike."""
import asyncio
from types import SimpleNamespace

from backend.vivaly import spot, wick
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings


def test_spot_names():
    pairs = {'PEPEUSDT', 'XUSDT', 'LUNAUSDT', 'SHIBUSDT'}
    assert spot.spot_name('XUSDT', pairs) == 'XUSDT'
    assert spot.spot_name('1000PEPEUSDT', pairs) == 'PEPEUSDT'
    assert spot.spot_name('1000SHIBUSDT', pairs) == 'SHIBUSDT'
    assert spot.spot_name('LUNA2USDT', pairs) == 'LUNAUSDT'
    assert spot.spot_name('HYPEUSDT', pairs) is None


def make_spot(coins=('XUSDT',)):
    sp = spot.Spot()
    sp.pairs = {'XUSDT'}
    sp.map = {c: spot.spot_name(c, sp.pairs) for c in coins if spot.spot_name(c, sp.pairs)}
    sp.back = {p: [c for c, q in sp.map.items() if q == p] for p in set(sp.map.values())}
    sp.state = 'LIVE'
    return sp


def test_spot_reference_is_the_close_of_the_minute_and_drop():
    sp = make_spot()
    sp.trade('XUSDT', 630, 10.0)
    sp.trade('XUSDT', 655, 10.2)                    # the last trade of minute 600: its close
    assert sp.ref('XUSDT', 600) == 10.2             # no trade after the minute yet
    sp.trade('XUSDT', 661, 10.0)
    sp.trade('XUSDT', 670, 9.5)
    assert sp.ref('XUSDT', 600) == 10.2
    assert abs(sp.drop('XUSDT', 600) - (1 - 9.5 / 10.2) * 100) < 1e-9
    sp.trade('XUSDT', 640, 1.0)                     # an older trade (replay): ignored
    assert sp.last['XUSDT'][1] == 9.5
    assert sp.ref('YUSDT', 600) is None and sp.drop('YUSDT', 600) is None


def live_with_spot(s, store, sp):
    live = wick.Live(store, s)
    live.spot = sp
    return live


def test_quote_needs_spot_and_skips_when_spot_fell_as_much():
    s = Settings()
    assert s.wick_spot and s.wick_spot_gap_pct == 2.0
    store = Store(':memory:')
    sp = make_spot(('XUSDT', 'NOSPOTUSDT'))
    live = live_with_spot(s, store, sp)
    assert wick.TITLE == 'Шпильки + фильтр' and live.spot_limit() == 6.0
    live.minute('NOSPOTUSDT', 600, 100.0)
    assert live.quote('NOSPOTUSDT', 96.0, 665) is None              # no spot pair: no order
    live.minute('XUSDT', 600, 100.0)
    sp.trade('XUSDT', 655, 10.0)
    sp.trade('XUSDT', 662, 9.3)                                     # spot -7 %: fell as much as the futures
    assert live.quote('XUSDT', 96.9, 665) is None
    assert live.stats and list(live.stats.values())[0]['skipped'] == 1
    live.minute('XUSDT', 660, 100.0)
    sp.trade('XUSDT', 715, 10.0)
    sp.trade('XUSDT', 722, 9.8)                                     # spot -2 %: futures alone -> the order goes
    g = live.quote('XUSDT', 96.9, 725)
    assert g and abs(g['spot_pct'] + 2.0) < 1e-6
    sp.state = 'RECONNECTING'
    live.minute('XUSDT', 720, 100.0)
    assert live.quote('XUSDT', 96.9, 785) is None                   # spot stream down: no order


def test_filter_off_keeps_the_old_rule():
    s = Settings(wick_spot=False)
    live = live_with_spot(s, Store(':memory:'), make_spot(()))
    live.minute('NOSPOTUSDT', 600, 100.0)
    assert live.quote('NOSPOTUSDT', 96.9, 665) is not None


def engine(s, store, paper, live, quotes, sp, intents=None, withdrawn=None):
    async def withdraw_wick(cids):
        withdrawn.extend(cids)
        return len(cids)
    real = SimpleNamespace(armed=False, limits=RealSettings(strategy='wick'), free_slots=lambda: 1,
                           state=dict(positions={}, intents=intents or {}), withdraw_wick=withdraw_wick, error=lambda e: None)
    eng = SimpleNamespace(settings=s, paper=paper, wick=live, pump=None, real=real, errors={}, model=None, store=store,
                          universe=[], spot=sp, spot_withdrawing=set(),
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    eng.withdraw_wick_real = lambda sym, cids, d: Engine.withdraw_wick_real(eng, sym, cids, d)
    return eng


def test_paper_order_is_withdrawn_when_spot_falls_as_deep_and_kept_otherwise():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    sp = make_spot()
    live = live_with_spot(s, store, sp)
    live.minute('XUSDT', 600, 100.0)
    sp.trade('XUSDT', 655, 10.0)
    sp.trade('XUSDT', 662, 9.8)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = engine(s, store, paper, live, quotes, sp)
    g = live.quote('XUSDT', 96.9, 665)
    asyncio.run(Engine.enter_wick(eng, g, 665))
    p = paper.positions['W']['XUSDT']
    assert p['pending'] and p['decision']['ref_t'] == 600 and p['decision']['spot_filter']
    sp.trade('XUSDT', 668, 9.5)                                     # spot -5 %: still 3 % above the futures limit
    Engine.wick_spot_check(eng, 'XUSDT', 668)
    assert 'XUSDT' in paper.positions['W']
    sp.trade('XUSDT', 670, 9.39)                                    # spot -6.1 %: the order goes away
    Engine.wick_spot_check(eng, 'XUSDT', 670)
    assert 'XUSDT' not in paper.positions['W']
    assert paper.tick('XUSDT', 91.0, 91.1, 672) == [] and 'XUSDT' not in paper.positions['W']
    today = list(live.stats.values())[0]
    assert today['placed'] == 1 and today['withdrawn'] == 1


def test_a_filled_order_is_not_touched_by_spot():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    sp = make_spot()
    live = live_with_spot(s, store, sp)
    live.minute('XUSDT', 600, 100.0)
    sp.trade('XUSDT', 655, 10.0)
    sp.trade('XUSDT', 662, 9.8)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = engine(s, store, paper, live, quotes, sp)
    asyncio.run(Engine.enter_wick(eng, live.quote('XUSDT', 96.9, 665), 665))
    paper.tick('XUSDT', 91.9, 92.0, 680)                            # filled while spot was -2 %
    sp.trade('XUSDT', 690, 9.0)
    Engine.wick_spot_check(eng, 'XUSDT', 690)
    p = paper.positions['W']['XUSDT']
    assert not p['pending'] and p['entry'] == 92.0


def test_real_wick_limit_is_withdrawn_too():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    sp = make_spot()
    live = live_with_spot(s, store, sp)
    sp.trade('XUSDT', 655, 10.0)
    sp.trade('XUSDT', 670, 9.3)
    intents = {'vv-el-1': dict(kind='entry', symbol='XUSDT', limit=True, ctx=dict(decision=dict(strategy='wick', ref_t=600))),
               'vv-el-2': dict(kind='entry', symbol='XUSDT', limit=True, ctx=dict(decision=dict(strategy='scalp')))}
    withdrawn = []
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=670)}
    eng = engine(s, store, paper, live, quotes, sp, intents, withdrawn)

    async def run():
        Engine.wick_spot_check(eng, 'XUSDT', 670)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    asyncio.run(run())
    assert withdrawn == ['vv-el-1']
