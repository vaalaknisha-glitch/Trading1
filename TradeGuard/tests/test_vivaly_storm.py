"""Owner 3.11 21:41 PC «Шорт буря»: the «Шорт пампа» entry only on stormy coins (1-minute ATR), paper account T, real on
the owner's choice (first in «Авто»)."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.vivaly import pump
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings


def ring(n=400, start=1_800_000_000 - 1_800_000_000 % 900, swing=0.002, seed=1):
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
    t, x = ring(300)
    x[100:103, :4] = np.nan                       # a gap of three minutes
    for end in (t[150], t[-1]):
        assert np.isclose(pump.atr1m_pct(t, x, end), year_check_atr(t, x, end), rtol=1e-9)
    assert pump.atr1m_pct(t, x, t[-1] + 60) is None      # the minute is not there yet


def test_paper_t_splits_the_deposit_and_keeps_the_result():
    s = Settings()
    assert s.storm_on() and np.isclose(s.storm_atr1m_pct, 1.234)
    paper = Paper(Store(':memory:'), s)
    a = paper.accounts['T']
    assert a.leverage == 5 and a.max_positions == 10
    d = dict(target='scalp15', strategy='storm', market=True, rr=3.0, t=0, share_pct=10.0)
    p = paper.open('T', 'XUSDT', 'SHORT', 100.0, 100.01, 5.0, 0, d)
    assert p and np.isclose(p['margin'], 10.0) and np.isclose(p['take_pct'], 15.0)
    for i in range(9):
        assert paper.open('T', f'C{i}USDT', 'SHORT', 50.0, 50.01, 5.0, 0, d)
    assert paper.open('T', 'ZUSDT', 'SHORT', 50.0, 50.01, 5.0, 0, d) is None      # ten at once
    assert paper.start('T') == 100.0 and paper.start('H') is None


def test_real_choice_and_auto_take_storm_first():
    assert RealSettings(strategy='storm').strategy == 'storm'
    eng = SimpleNamespace(settings=Settings(), pump=object(), wick=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert Engine.real_rules(eng)[:2] == ['storm', 'pump']
    eng.real.limits = RealSettings(strategy='storm')
    assert Engine.real_strategy(eng) == 'storm' and Engine.real_follows(eng, 'storm') and not Engine.real_follows(eng, 'pump')
    eng.settings = Settings(storm=False)
    assert Engine.real_strategy(eng) == 'pump'               # «Буря» off: real falls back to «Шорт пампа»


def run_entry(swing, strategy='auto'):
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = pump.Live(store, s)
    t, x = ring(300, swing=swing)
    live.pending['XUSDT'] = dict(t=int(t[-30]), peak=102.5, atr=0.01, body=4.0, vol_x=5.0, until=int(t[-1]) + 3600, firing=True)
    entered = []

    async def enter(sym, side, stop_pct, decision):
        entered.append(decision['strategy'])
        return True
    real = SimpleNamespace(armed=True, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, enter=enter,
                           error=lambda e: None)
    eng = SimpleNamespace(settings=s, paper=paper, pump=live, real=real, errors={}, wick=None,
                          rings={'XUSDT': SimpleNamespace(peek=lambda: (t, x))},
                          feed=SimpleNamespace(quotes={'XUSDT': dict(bid=102.0, ask=102.01, t=0)}))
    g = dict(live.pending['XUSDT'], symbol='XUSDT', minute=int(t[-1]))
    asyncio.run(Engine.enter_pump(eng, g, 1000))
    return paper, entered, eng, pump.atr1m_pct(t, x, int(t[-1]))


def test_stormy_coin_opens_h_and_t_and_real_once_as_storm():
    paper, entered, eng, a1 = run_entry(swing=0.012)
    assert a1 >= 1.234 and not eng.errors
    assert 'XUSDT' in paper.positions['H'] and 'XUSDT' in paper.positions['T']
    assert paper.positions['T']['XUSDT']['decision']['strategy'] == 'storm'
    assert entered == ['storm']                             # «Авто»: one real trade, as «Буря»


def test_calm_coin_opens_only_h():
    paper, entered, eng, a1 = run_entry(swing=0.001)
    assert a1 < 1.234 and not eng.errors
    assert 'XUSDT' in paper.positions['H'] and 'XUSDT' not in paper.positions['T']
    assert entered == ['pump']
    paper, entered, eng, _ = run_entry(swing=0.001, strategy='storm')
    assert entered == []                                    # real follows only «Буря»: a calm coin is not taken
