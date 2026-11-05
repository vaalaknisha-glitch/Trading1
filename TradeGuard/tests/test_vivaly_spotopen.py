"""Owner 5.11 «Шорт при открытии спота» (spotopen.py): Binance opens the spot pair of a perpetual 7+ days old -> SHORT the
perpetual 5 min later for 60 min, paper account Z (100 USDT, 10x, one trade), real on the owner's choice and in «Авто»."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import ladder, spotopen
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

DAY = 86400
T0 = 1_800_000_000 - 1_800_000_000 % 3600          # a spot open at a whole hour


def test_settings_account_and_stop():
    s = Settings()
    assert s.spotopen_on() and (s.spotopen_min_perp_days, s.spotopen_delay_min, s.spotopen_late_min, s.spotopen_hold_min,
                                s.spotopen_stop_pct) == (7, 5, 15, 60, 15.0)
    a = s.spotopen_account()
    assert a.name == 'Z' and a.leverage == 10 and a.max_positions == 1 and np.isclose(a.margin, 100.0)
    assert 'Z' in Paper(Store(':memory:'), s).accounts
    assert RealSettings(strategy='spotopen').strategy == 'spotopen'
    assert s.spotopen_stop(1) == 15.0                                  # 1x: the rule's +15 %
    assert 8 < s.spotopen_stop(10) < 9.5                               # 10x: just before liquidation (~9.5 %)
    assert s.spotopen_stop(10) == s.ladder_stop_pct(10)


def test_fut_for_maps_spot_pairs_to_perpetuals():
    m = spotopen.fut_for({'1000PEPEUSDT': 1, 'LUNA2USDT': 1, 'XUSDT': 1, '1MBABYDOGEUSDT': 1})
    assert m['PEPEUSDT'] == '1000PEPEUSDT' and m['LUNAUSDT'] == 'LUNA2USDT' and m['XUSDT'] == 'XUSDT'
    assert m['BABYDOGEUSDT'] == '1MBABYDOGEUSDT' and 'BTCUSDT' not in m


class FakeSpot:
    def __init__(self, pairs):
        self.pairs = dict(pairs)          # spot pair -> (status, first candle open s)
        self.calls = []

    async def get(self, path, **kw):
        self.calls.append((path, kw.get('symbol')))
        if path.endswith('ticker/price'):
            return [dict(symbol=k, price='1') for k in self.pairs]
        st, t = self.pairs[kw['symbol']]
        if path.endswith('exchangeInfo'):
            return dict(symbols=[dict(symbol=kw['symbol'], status=st)])
        return [[t * 1000, '1', '1', '1', '1', '0']]


def perps_of(d):
    async def get():
        return d
    return get


def test_minute_finds_a_spot_open_and_enters_five_minutes_later():
    s = Settings()
    live = spotopen.Live(Store(':memory:'), s)
    day = T0 // DAY
    perps = perps_of({'AUSDT': day - 30, 'BUSDT': day - 3, '1000CUSDT': day - 60, 'OLDUSDT': day - 400})
    spot = FakeSpot({'OLDUSDT': ('TRADING', T0 - 300 * DAY), 'ETHUSDT': ('TRADING', T0 - 2000 * DAY)})
    assert asyncio.run(live.minute(T0 - 120, perps, spot.get)) == []    # first run: today's pairs are only remembered
    assert live.known == {'OLDUSDT', 'ETHUSDT'}
    # announced: in the price list, not trading yet -> asked again next minute
    spot.pairs['AUSDT'] = ('PRE_TRADING', T0)
    assert asyncio.run(live.minute(T0 - 60, perps, spot.get)) == [] and 'AUSDT' not in live.known
    # the spot opens at T0: A (perpetual 30 days), B (3 days: too young), C (1000C perpetual), D (no perpetual)
    spot.pairs.update(AUSDT=('TRADING', T0), BUSDT=('TRADING', T0), CUSDT=('TRADING', T0), DUSDT=('TRADING', T0))
    assert asyncio.run(live.minute(T0 + 60, perps, spot.get)) == []
    assert set(live.pending) == {'AUSDT', '1000CUSDT'} and live.pending['AUSDT']['perp_days'] == 30
    assert ('/api/v3/exchangeInfo', 'DUSDT') not in spot.calls             # no perpetual: not asked
    assert any('фьючерсу только 3' in r['what'] for r in live.recent)
    assert asyncio.run(live.minute(T0 + 240, perps, spot.get)) == []      # 4 min: still waiting
    due = asyncio.run(live.minute(T0 + 300, perps, spot.get))
    assert sorted(g['symbol'] for g in due) == ['1000CUSDT', 'AUSDT'] and due[0]['open_t'] == T0
    assert not live.pending
    assert asyncio.run(live.minute(T0 + 360, perps, spot.get)) == []      # once only


def test_a_pair_seen_late_or_an_old_pair_back_is_not_traded():
    s = Settings()
    live = spotopen.Live(Store(':memory:'), s)
    day = T0 // DAY
    perps = perps_of({'AUSDT': day - 30, 'BUSDT': day - 30})
    spot = FakeSpot({'ETHUSDT': ('TRADING', 0)})
    asyncio.run(live.minute(T0, perps, spot.get))
    spot.pairs.update(AUSDT=('TRADING', T0 - 20 * 60), BUSDT=('TRADING', T0 - 900 * DAY))   # bot was down 20 min / old pair
    assert asyncio.run(live.minute(T0 + 60, perps, spot.get)) == [] and not live.pending
    assert any('поздно' in r['what'] for r in live.recent)
    # a restart between the spot open and the entry: the state survives
    store = Store(':memory:')
    a = spotopen.Live(store, s)
    spot2 = FakeSpot({'ETHUSDT': ('TRADING', 0)})
    asyncio.run(a.minute(T0 - 60, perps, spot2.get))
    spot2.pairs['AUSDT'] = ('TRADING', T0)
    asyncio.run(a.minute(T0 + 60, perps, spot2.get))
    b = spotopen.Live(store, s)
    assert [g['symbol'] for g in asyncio.run(b.minute(T0 + 300, perps, spot2.get))] == ['AUSDT']


def engine(s, store, paper, quotes, strategy='spotopen', armed=False):
    entered = []

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision['strategy'], decision['max_leverage'], decision['stop_cap_liq']))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, state=dict(positions={}),
                           enter=enter, error=lambda exc: None)
    eng = SimpleNamespace(settings=s, paper=paper, spotopen=spotopen.Live(store, s), pump=None, wick=None, cascade=None,
                          premium=None, ladder=None, real=real, errors={}, model=None, store=store, universe=['XUSDT'],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    return eng, entered


def test_engine_enters_paper_z_short_with_the_liquidation_stop_and_closes_after_60_min():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    t = T0 + 300
    quotes = {'XUSDT': dict(bid=10.0, ask=10.001, t=t)}
    eng, entered = engine(s, store, paper, quotes, armed=True)
    g = dict(symbol='XUSDT', spot='XUSDT', open_t=T0, perp_days=30)
    asyncio.run(Engine.enter_spotopen(eng, g, t))
    p = paper.positions['Z']['XUSDT']
    assert p['side'] == 'SHORT' and np.isclose(p['margin'], 100.0)
    assert np.isclose(p['stop_pct'], s.spotopen_stop(10)) and p['stop'] < p['liquidation']   # stop before liquidation
    ladder.setup(p, s)
    assert p['take_pct'] is None and not eng.errors
    assert entered == [('XUSDT', 'SHORT', 15.0, 'spotopen', 10, True)]    # real: +15 %, capped by its coin bracket
    assert paper.tick('XUSDT', 8.0, 8.001, t + 60) == []                  # no take: a big drop does not close it
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    paper.since = lambda account: None
    quotes['XUSDT'].update(bid=9.5, ask=9.501, t=t + 59 * 60)
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' in paper.positions['Z']
    quotes['XUSDT']['t'] = t + 60 * 60 + 5
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['Z']
    tr = store.trades('Z')[0]
    assert tr['reason'] == 'TIME_60' and tr['pnl'] > 0


def test_paper_squeeze_hits_the_stop_before_liquidation():
    s = Settings()
    paper = Paper(Store(':memory:'), s)
    stop = s.spotopen_stop(10)
    d = dict(target='scalp15', strategy='spotopen', market=True, no_take=True, t=0)
    p = paper.open('Z', 'XUSDT', 'SHORT', 100.0, 100.01, stop, 0, d)
    closed = paper.tick('XUSDT', p['stop'], p['stop'] * 1.001, 60)
    assert closed and -100 < closed[0]['pnl'] < -85                    # ~ -90 % of the 100 USDT margin at 10x


def test_real_auto_takes_it_and_the_owner_can_pick_it():
    s = Settings()
    eng = SimpleNamespace(settings=s, pump=object(), wick=object(), cascade=None, premium=None, ladder=None,
                          spotopen=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'spotopen' in Engine.real_rules(eng)
    assert Engine.real_follows(eng, 'spotopen')
    eng.settings = Settings(spotopen_in_auto=False)
    assert not Engine.real_follows(eng, 'spotopen')
    eng.real.limits = RealSettings(strategy='spotopen')
    assert Engine.real_strategy(eng) == 'spotopen' and Engine.real_follows(eng, 'spotopen')
    eng.spotopen = None
    assert 'spotopen' not in Engine.real_rules(eng)
