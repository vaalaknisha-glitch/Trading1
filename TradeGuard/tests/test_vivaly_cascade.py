"""Owner 4.11 00:43 PC «Каскадный лонг» (cascade.py): LONG at market on a dump at the storm start when other coins dumped
just before, paper account L, real on the owner's choice (and in «Авто»)."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.vivaly import cascade, ladder
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

START = 1_800_000_000 - 1_800_000_000 % 900


def dump_coin(n=400, crash=True, start=START):
    """Calm minutes around 100, then 59 minutes sliding to 90 and (crash) one wide minute closing at 88."""
    t = start + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    c = np.full(n, 100.0)
    c[n - 60:n - 1] = np.linspace(100, 90, 59)
    c[-1] = 88.0 if crash else 89.9
    o = np.r_[100.0, c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']] = np.maximum(o, c) * 1.001
    x[:, C['low']] = np.minimum(o, c) * 0.999
    if crash:
        x[-1, C['high']], x[-1, C['low']] = 92.0, 75.0
    x[:, C['quote_volume']] = 1000.0
    return t, x


def test_settings_and_account():
    s = Settings(cascade=True)
    assert s.cascade_on() and (s.cascade_atr1m_pct, s.cascade_drop_pct, s.cascade_window_min, s.cascade_n,
                                s.cascade_stop_pct, s.cascade_hold_min) == (1.234, 9.56, 30, 1, 8.5, 60)
    a = s.cascade_account()
    assert a.name == 'L' and a.leverage == 10 and a.max_positions == 5 and np.isclose(a.margin, 100.0)   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    paper = Paper(Store(':memory:'), s)
    assert 'L' in paper.accounts and paper.start('L') is None and paper.fixed('L')   # owner 10.11 23:35 PC: fixed 100 USDT a trade
    assert RealSettings(strategy='cascade').strategy == 'cascade'


def test_only_a_dump_at_the_storm_start_after_another_dump_fires():
    s = Settings(cascade=True)
    live = cascade.Live(Store(':memory:'), s)
    t, x = dump_coin()
    end = int(t[-1])
    assert live.minute('AUSDT', end, t, x) is None                 # the first dump: lone, only noted
    assert live.recent[-1]['what'].startswith('одиночный')
    t2, x2 = dump_coin(start=START + 600)                           # 10 min later another coin
    g = live.minute('BUSDT', int(t2[-1]), t2, x2)
    assert g and g['cascade'] == 1 and g['drop_pct'] <= -9.56 and g['atr1m_pct'] >= 1.234
    assert live.minute('BUSDT', int(t2[-1]), t2, x2) is None        # once per storm start (cooldown)
    t3, x3 = dump_coin(crash=False, start=START + 900)               # a slide without the storm: nothing
    assert live.minute('CUSDT', int(t3[-1]), t3, x3) is None
    t4, x4 = dump_coin(start=START + 600 + 31 * 60)                  # 31 min after the last dump: the window is 30 min
    assert live.minute('DUSDT', int(t4[-1]), t4, x4) is None        # B dumped 31 min before: out of the 30-min window
    t5, x5 = dump_coin(start=START + 600 + 35 * 60)                  # D's dump (4 min before) counts for E
    x5[-2, C['high']], x5[-2, C['low']] = 95.0, 75.0                 # but E was stormy the minute before: not the start
    assert live.minute('EUSDT', int(t5[-1]), t5, x5) is None



def small_coin(start, close=93.0):
    """Like dump_coin, but the storm minute closes only ~7 % below the hour before (a smaller fall)."""
    t, x = dump_coin(start=start)
    x[-1, C['close']], x[-1, C['high']], x[-1, C['low']] = close, 97.0, 75.0
    return t, x


def test_a_smaller_fall_enters_only_inside_a_cascade_and_starts_none():
    """Owner 4.11 01:23 PC: inside a cascade a fall from cascade_small_drop_pct (5 %) at the storm start enters too."""
    s = Settings(cascade=True)
    assert s.cascade_small_drop_pct == 5.0
    live = cascade.Live(Store(':memory:'), s)
    t0, x0 = small_coin(START - 3600)
    assert live.minute('ZUSDT', int(t0[-1]), t0, x0) is None        # a lone smaller fall: nothing, not even noted
    assert not live.recent and not live.dumps
    t, x = dump_coin()
    assert live.minute('AUSDT', int(t[-1]), t, x) is None            # a big lone dump: noted, starts the cascade
    t2, x2 = small_coin(START + 600)
    g = live.minute('BUSDT', int(t2[-1]), t2, x2)
    assert g and g['small'] and g['cascade'] == 1 and -9.56 < g['drop_pct'] <= -5
    t3, x3 = small_coin(START + 900, close=96.0)                      # -4 %: not enough even in a cascade
    assert live.minute('CUSDT', int(t3[-1]), t3, x3) is None
    t4, x4 = dump_coin(start=START + 32 * 60)                        # A is 32 min back, B only a smaller fall: lone
    assert live.minute('DUSDT', int(t4[-1]), t4, x4) is None
    off = Settings(cascade=True, cascade_small_drop_pct=0)
    live2 = cascade.Live(Store(':memory:'), off)
    live2.minute('AUSDT', int(t[-1]), t, x)
    assert live2.minute('BUSDT', int(t2[-1]), t2, x2) is None        # 0 = off


def engine(s, store, paper, quotes, strategy='cascade', armed=False):
    entered = []

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision['strategy']))
        return True
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, state=dict(positions={}),
                           enter=enter, error=lambda exc: None)
    eng = SimpleNamespace(settings=s, paper=paper, cascade=cascade.Live(store, s), wick=None, real=real,
                          errors={}, model=None, store=store, universe=[],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    return eng, entered


def test_engine_enters_paper_l_at_market_without_a_take_and_closes_on_the_timer():
    s = Settings(cascade=True)
    store = Store(':memory:')
    paper = Paper(store, s)
    quotes = {'XUSDT': dict(bid=88.0, ask=88.02, t=1000)}
    eng, entered = engine(s, store, paper, quotes, armed=True)
    g = dict(symbol='XUSDT', t=940, drop_pct=-12.0, atr1m_pct=1.8, cascade=2)
    asyncio.run(Engine.enter_cascade(eng, g, 1000))
    p = paper.positions['L']['XUSDT']
    assert p['side'] == 'LONG' and np.isclose(p['margin'], 100.0) and np.isclose(p["stop_pct"], 8.5)
    ladder.setup(p, s)
    assert p['take_pct'] is None and not eng.errors
    assert entered == [("XUSDT", "LONG", 8.5, "cascade")]           # real follows its choice
    assert paper.tick('XUSDT', 120.0, 120.1, 1100) == []              # no take: a big jump does not close it
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    paper.since = lambda account: None
    quotes['XUSDT'].update(bid=95.0, ask=95.02, t=1000 + 59 * 60)
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' in paper.positions['L']
    quotes['XUSDT']['t'] = 1000 + 60 * 60 + 5
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['L']


def test_paper_stop_at_minus_8_5_fits_10x():
    s = Settings(cascade=True)
    paper = Paper(Store(':memory:'), s)
    d = dict(target='scalp15', strategy='cascade', market=True, no_take=True, t=0, share_pct=10.0)
    p = paper.open('L', 'XUSDT', 'LONG', 100.0, 100.01, s.cascade_stop_pct, 0, d)
    assert p is not None                                             # -8.5 % + costs fits inside 10x liquidation
    stop = p['stop']
    assert np.isclose(stop, p['entry'] * 0.915)
    closed = paper.tick('XUSDT', stop * 0.999, stop, 60)
    assert closed and closed[0]['reason'] in ('STOP', 'SL')


def test_real_auto_leaves_the_cascade_long_out_unless_asked():
    s = Settings(cascade=True)
    eng = SimpleNamespace(settings=s, wick=object(), cascade=object(),
                          real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    assert Engine.real_rules(eng) == ['wick', 'cascade']    # owner 5.11 20:10 PC: «Шорт пампа» / «Шорт буря» removed
    assert not Engine.real_follows(eng, 'cascade')          # owner 4.11: failed 2024-2025, not in «Авто»
    assert Engine.real_follows(eng, 'wick')
    eng.settings = Settings(cascade=True, cascade_in_auto=True)
    assert Engine.real_follows(eng, 'cascade')
    eng.real.limits = RealSettings(strategy='wick')
    assert not Engine.real_follows(eng, 'cascade')
    eng.real.limits = RealSettings(strategy='cascade')
    assert Engine.real_strategy(eng) == 'cascade' and Engine.real_follows(eng, 'cascade')


def test_cascade_long_is_mothballed_by_default():
    # owner 4.11 PC: failed the 2024 / 01-10.2025 check -> off (paper L, real and «Авто»); cascade=True brings it back
    s = Settings()
    assert not s.cascade_on()
    eng = SimpleNamespace(settings=s, wick=object(), cascade=None,
                          real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'cascade' not in Engine.real_rules(eng)


# owner 5.11 20:10 PC: atr1m_pct moved from pump.py (removed with «Шорт пампа» / «Шорт буря») to cascade.py
def atr_ring(n=400, start=1_800_000_000 - 1_800_000_000 % 900, swing=0.002, seed=1):
    rng = np.random.default_rng(seed)
    t = start + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    c = 100 * np.cumprod(1 + rng.normal(0, swing, n))
    o = np.r_[100, c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']] = np.maximum(o, c) * (1 + rng.uniform(0, swing, n))
    x[:, C['low']] = np.minimum(o, c) * (1 - rng.uniform(0, swing, n))
    x[:, C['quote_volume']] = 1000.0
    return t, x


def year_check_atr(t, x, end):
    """The year check's way (vyhod_zatuh_2026-11-03/ind.py): pandas, missing minutes flat at the last close."""
    df = pd.DataFrame(x[:, [C['open'], C['high'], C['low'], C['close']]], columns=list('ohlc'))
    df['c'] = df['c'].ffill()
    for k in 'ohl':
        df[k] = df[k].fillna(df['c'])
    h, l, c = df.h, df.l, df.c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    i = int(np.searchsorted(t, end))
    return float(atr.iloc[i] / c.iloc[i] * 100)


def test_atr1m_matches_the_year_check():
    t, x = atr_ring(300)
    x[100:103, :4] = np.nan                       # a gap of three minutes
    for end in (t[150], t[-1]):
        assert np.isclose(cascade.atr1m_pct(t, x, end), year_check_atr(t, x, end), rtol=1e-9)
    assert cascade.atr1m_pct(t, x, t[-1] + 60) is None      # the minute is not there yet
