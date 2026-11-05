"""Owner 5.11 «Шорт дисконт→премиум» (premium.py): SHORT when a coin's premium index flips from a day of discount to
premium, paper account D (100 USDT, 10x, one trade), real on the owner's choice and in «Авто»."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import ladder, premium
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

H = 3600
BOUNDARY = 1_800_000_000 - 1_800_000_000 % H


def klines(closes, last_open):
    """REST premium klines, oldest first, the last one opening at last_open (s)."""
    n = len(closes)
    return [[(last_open - (n - 1 - i) * H) * 1000, '0', '0', '0', str(c), '0', 0, '0', 0, '0', 0, '0']
            for i, c in enumerate(closes)]


def test_settings_and_account():
    s = Settings()
    assert s.premium_on() and (s.premium_prev_mean_pct, s.premium_flip_pct, s.premium_min_turnover_usdt,
                               s.premium_stop_pct, s.premium_hold_min, s.premium_cooldown_h) == (-0.2, 0.1, 20e6, 8.0, 720, 24)
    a = s.premium_account()
    assert a.name == 'D' and a.leverage == 10 and a.max_positions == 1 and np.isclose(a.margin, 100.0)
    paper = Paper(Store(':memory:'), s)
    assert 'D' in paper.accounts and paper.start('D') is None      # one trade = the whole deposit, like H
    assert RealSettings(strategy='premium').strategy == 'premium'


def test_signal_needs_a_day_of_discount_then_premium():
    s = Settings()
    hour = BOUNDARY - H
    rows = klines([-0.003] * 24 + [0.0012, 0.0005], BOUNDARY)          # + the hour just opened (ignored)
    g = premium.signal(rows, hour, s)
    assert g and g['prev_mean_pct'] == -0.3 and g['premium_pct'] == 0.12
    assert premium.signal(klines([-0.003] * 24 + [0.0009], hour), hour, s) is None     # premium below +0.1 %
    assert premium.signal(klines([-0.0015] * 24 + [0.002], hour), hour, s) is None     # discount not deep enough
    assert premium.signal(klines([-0.003] * 23 + [0.002], hour), hour, s) is None      # 23 hours only
    closes = [-0.003] * 24 + [0.002]
    closes[5] = 0.03                                                    # one hour of premium lifts the mean above -0.2 %
    assert premium.signal(klines(closes, hour), hour, s) is None


class FakeFeed:
    def __init__(self, data, turnover):
        self.data, self.turnover, self.calls = data, turnover, []

    async def candidates(self):
        return {k: 1 for k in self.turnover}

    async def get(self, path, weight=1, **kw):
        self.calls.append((path, kw.get('symbol')))
        if path.endswith('ticker/24hr'):
            return [dict(symbol=k, quoteVolume=str(v)) for k, v in self.turnover.items()]
        return self.data[kw['symbol']]


def test_scan_turnover_order_and_cooldown():
    s = Settings()
    live = premium.Live(Store(':memory:'), s)
    flip = klines([-0.003] * 24 + [0.002, 0.0], BOUNDARY)
    flat = klines([0.0] * 26, BOUNDARY)
    feed = FakeFeed(dict(AUSDT=flip, BUSDT=flip, CUSDT=flip, DUSDT=flat),
                    dict(AUSDT=30e6, BUSDT=90e6, CUSDT=5e6, DUSDT=50e6))
    got = asyncio.run(live.scan(feed, BOUNDARY))
    assert [g['symbol'] for g in got] == ['BUSDT', 'AUSDT']           # C: turnover below 20 M; largest first
    assert ('/fapi/v1/premiumIndexKlines', 'CUSDT') not in feed.calls
    assert asyncio.run(live.scan(feed, BOUNDARY + 60)) == []           # not an hour boundary
    later = BOUNDARY + 5 * H                                           # within 24 h: A and B cool down
    feed.data = {k: klines([-0.003] * 24 + [0.002, 0.0], later) for k in 'ABC'}
    feed.data = {k + 'USDT': v for k, v in feed.data.items()} | dict(DUSDT=klines([0.0] * 26, later))
    assert asyncio.run(live.scan(feed, later)) == []
    assert ('/fapi/v1/premiumIndexKlines', 'AUSDT') not in feed.calls[-3:]
    day = BOUNDARY + 24 * H
    feed.data = {k: klines([-0.003] * 24 + [0.002, 0.0], day) for k in ('AUSDT', 'BUSDT', 'CUSDT')} | dict(DUSDT=klines([0.0] * 26, day))
    assert [g['symbol'] for g in asyncio.run(live.scan(feed, day))] == ['BUSDT', 'AUSDT']


def engine(s, store, paper, quotes, strategy='premium', armed=False):
    entered = []

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision['strategy'], decision['max_leverage']))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, state=dict(positions={}),
                           enter=enter, error=lambda exc: None)
    eng = SimpleNamespace(settings=s, paper=paper, premium=premium.Live(store, s), pump=None, wick=None, cascade=None,
                          real=real, errors={}, model=None, store=store, universe=['XUSDT'],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    return eng, entered


def test_engine_enters_paper_d_short_without_a_take_and_closes_after_12_hours():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    quotes = {'XUSDT': dict(bid=10.0, ask=10.001, t=BOUNDARY + 5)}
    eng, entered = engine(s, store, paper, quotes, armed=True)
    g = dict(symbol='XUSDT', hour=BOUNDARY - H, prev_mean_pct=-0.3, premium_pct=0.12, turnover=3e7)
    asyncio.run(Engine.enter_premium(eng, g, BOUNDARY + 5))
    p = paper.positions['D']['XUSDT']
    assert p['side'] == 'SHORT' and np.isclose(p['margin'], 100.0) and np.isclose(p['stop_pct'], 8.0)
    assert np.isclose(p['stop'], p['entry'] * 1.08)                   # 8 % stop fits inside 10x liquidation
    ladder.setup(p, s)
    assert p['take_pct'] is None and not eng.errors
    assert entered == [('XUSDT', 'SHORT', 8.0, 'premium', 10)]
    assert paper.tick('XUSDT', 5.0, 5.001, BOUNDARY + 60) == []        # no take: a big drop does not close it
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    paper.since = lambda account: None
    quotes['XUSDT'].update(bid=9.0, ask=9.001, t=BOUNDARY + 5 + 719 * 60)
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' in paper.positions['D']
    quotes['XUSDT']['t'] = BOUNDARY + 5 + 720 * 60 + 5
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['D']
    t = store.trades('D')[0]
    assert t['reason'] == 'TIME_720' and t['pnl'] > 0


def test_paper_stop_at_plus_8():
    s = Settings()
    paper = Paper(Store(':memory:'), s)
    d = dict(target='scalp15', strategy='premium', market=True, no_take=True, t=0)
    p = paper.open('D', 'XUSDT', 'SHORT', 100.0, 100.01, s.premium_stop_pct, 0, d)
    closed = paper.tick('XUSDT', p['stop'], p['stop'] * 1.001, 60)
    assert closed and closed[0]['pnl'] < -70                           # ~ -80 % of the 100 USDT margin at 10x


def test_real_auto_takes_it_and_the_owner_can_pick_it():
    s = Settings()
    eng = SimpleNamespace(settings=s, pump=object(), wick=object(), cascade=None, premium=object(),
                          real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'premium' in Engine.real_rules(eng)
    assert Engine.real_follows(eng, 'premium')
    eng.settings = Settings(premium_in_auto=False)
    assert not Engine.real_follows(eng, 'premium')
    eng.real.limits = RealSettings(strategy='premium')
    assert Engine.real_strategy(eng) == 'premium' and Engine.real_follows(eng, 'premium')
    eng.real.limits = RealSettings(strategy='pump')
    assert not Engine.real_follows(eng, 'premium')
    eng.premium = None
    assert 'premium' not in Engine.real_rules(eng)
