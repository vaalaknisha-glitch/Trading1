"""Owner 4.11 PC: «Каскадный лонг» also on the coins outside the list of 100 (cascade_wide.py)."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import cascade, cascade_wide
from backend.vivaly.bars import C, COLS
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings
from tests.test_vivaly_cascade import START, dump_coin


def rest_rows(t, x):
    """REST klines [open ms, o, h, l, c, v, close ms, q, n, V, Q] from test minutes."""
    return [[int(a) * 1000, x[i, C['open']], x[i, C['high']], x[i, C['low']], x[i, C['close']], 1.0, int(a) * 1000 + 59999,
             x[i, C['quote_volume']], 1, 0.5, 0.5] for i, a in enumerate(t)]


class FakeFeed:
    def __init__(self, now, minutes=None):
        self.t, self.quotes, self.calls, self.minutes = now, {}, [], minutes or {}
        self.subscribed = None

    def now(self):
        return self.t

    async def candidates(self):
        return {'AUSDT': 1, 'BUSDT': 1, 'SMALLUSDT': 1, 'LISTUSDT': 1}

    async def get(self, path, weight=1, **params):
        self.calls.append((path, params))
        if path == '/fapi/v1/ticker/24hr':
            return [dict(symbol='AUSDT', quoteVolume='5000000'), dict(symbol='BUSDT', quoteVolume='2500000'),
                    dict(symbol='SMALLUSDT', quoteVolume='900000'), dict(symbol='LISTUSDT', quoteVolume='9e9'),
                    dict(symbol='GONEUSDT', quoteVolume='9e9')]
        if path == '/fapi/v1/klines':
            return self.minutes.get(params['symbol'], [])
        if path == '/fapi/v1/ticker/bookTicker':
            return dict(bidPrice='88.0', askPrice='88.02')
        raise AssertionError(path)

    async def subscribe(self, symbols):
        self.subscribed = symbols


def engine(s, feed, paper=None):
    store = Store(':memory:')
    real = SimpleNamespace(armed=False, limits=RealSettings(strategy='cascade'), free_slots=lambda: 1, state=dict(positions={}),
                           error=lambda exc: None)
    eng = SimpleNamespace(settings=s, feed=feed, universe=['LISTUSDT'], cascade=cascade.Live(store, s), real=real,
                          paper=paper or Paper(Store(':memory:'), s), errors={}, store=store, pump=None, wick=None)
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    eng.follow_held = lambda: Engine.follow_held(eng)
    eng.entered = []

    async def enter(g, now):
        eng.entered.append(g)
    eng.enter_cascade = enter
    return eng


def test_settings_on_by_default():
    s = Settings(cascade=True)
    assert s.cascade_wide and s.cascade_wide_min_turnover_usdt == 2e6


def test_refresh_picks_other_coins_from_2m_and_loads_their_minutes():
    t, x = dump_coin()
    feed = FakeFeed(float(t[-1]) + 61, minutes={'AUSDT': rest_rows(t, x)})
    eng = engine(Settings(cascade=True), feed)
    w = cascade_wide.Wide(eng)
    asyncio.run(w.refresh())
    assert w.symbols == ['AUSDT', 'BUSDT']            # not the list coin, not < 2 M, not a coin no longer trading
    m = w.minutes['AUSDT']
    assert len(m.t) == len(t) and m.t[-1] == t[-1] and m.x[-1, C['close']] == 88.0
    assert w.parts() == 1 and w.mine(0, 1) == ['AUSDT', 'BUSDT']


def test_minutes_keep_the_grid_and_the_last_ring():
    m = cascade_wide.Minutes()
    row = np.full(len(COLS), 1.0)
    m.append(600, row)
    m.append(780, row * 2)                              # two minutes missing: NaN rows
    assert list(m.t) == [600, 660, 720, 780] and np.isnan(m.x[1, 0]) and m.x[3, 0] == 2
    m.append(720, row * 3)                              # a late minute fills its row
    assert m.x[2, 0] == 3
    for k in range(cascade_wide.RING + 10):
        m.append(840 + 60 * k, row)
    assert len(m.t) == cascade_wide.RING == len(m.x)


def test_a_wide_coin_dump_in_a_cascade_enters_and_counts_for_others():
    async def go():
        s = Settings(cascade=True)
        t, x = dump_coin()
        t2, x2 = dump_coin(start=START + 600)
        feed = FakeFeed(float(t[-1]) + 61)
        eng = engine(s, feed)
        w = cascade_wide.Wide(eng)
        w.minutes['AUSDT'] = cascade_wide.Minutes()
        for a, row in zip(t[:-1], x[:-1]):
            w.minutes['AUSDT'].append(int(a), row)
        assert w.minute('AUSDT', int(t[-1]), x[-1]) is None             # lone dump: noted
        w.minutes['BUSDT'] = cascade_wide.Minutes()
        for a, row in zip(t2[:-1], x2[:-1]):
            w.minutes['BUSDT'].append(int(a), row)
        feed.t = float(t2[-1]) + 61
        g = w.minute('BUSDT', int(t2[-1]), x2[-1])
        await asyncio.sleep(0)
        assert g and g['wide'] and g['cascade'] == 1 and eng.entered == [g]
        assert w.minute('LISTUSDT', int(t2[-1]), x2[-1]) is None       # list coins are checked by the main feed
    asyncio.run(go())


def test_enter_cascade_on_a_wide_coin_takes_a_rest_quote_and_follows_it():
    async def go():
        s = Settings(cascade=True)
        feed = FakeFeed(1000.0)
        paper = Paper(Store(':memory:'), s)
        eng = engine(s, feed, paper)
        eng.enter_cascade = lambda g, now: Engine.enter_cascade(eng, g, now)
        g = dict(symbol='AUSDT', t=940, drop_pct=-12.0, atr1m_pct=1.8, cascade=2, wide=True)
        await Engine.enter_cascade(eng, g, 1000.0)
        p = paper.positions['L']['AUSDT']
        assert p['side'] == 'LONG' and abs(p['entry'] - 88.02) < 0.1
        assert ('/fapi/v1/ticker/bookTicker', {'symbol': 'AUSDT'}) in feed.calls
        assert 'AUSDT' in feed.subscribed and 'LISTUSDT' in feed.subscribed      # quotes while the trade is open
        assert 'вне списка' in eng.cascade.recent[-1]['what']
    asyncio.run(go())


def test_stream_message_is_a_closed_minute_only():
    feed = FakeFeed(10_000.0)
    eng = engine(Settings(cascade=True), feed)
    w = cascade_wide.Wide(eng)
    k = dict(s='AUSDT', t=600000, T=659999, o='1', h='2', l='0.5', c='1.5', v='10', q='15', n=3, V='5', Q='7', x=False)
    w.message(dict(k=k))
    assert 'AUSDT' not in w.minutes
    w.message(dict(k=dict(k, x=True)))
    assert w.minutes['AUSDT'].t[-1] == 600 and w.minutes['AUSDT'].x[-1, C['close']] == 1.5
