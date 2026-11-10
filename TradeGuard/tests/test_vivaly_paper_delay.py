"""Owner 6.11 06:13 PC: a paper limit fills only on quotes at least Settings.paper_limit_delay_s (1 s) after it was placed,
as a real limit reaches Binance only 0.9-1.9 s after the signal (AERO 6.11 03:14 PC: paper Y and W filled within 10 ms on a
sub-second wick, real missed). «Лесенка Шпилек» (Y) was removed 10.11; its tests went with it."""
import asyncio

import numpy as np

from backend.vivaly import wick
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from test_vivaly_wick import engine as wick_engine


def test_default_delay_is_one_second():
    assert Settings().paper_limit_delay_s == 1.0


def test_wick_limit_waits_one_second_too():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    live.minute('XUSDT', 600, 100.0)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = wick_engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_wick(eng, live.quote('XUSDT', 96.9, 665), 665))
    p = paper.positions['W']['XUSDT']
    assert p['pending'] and np.isclose(p['limit'], 92.0)
    paper.tick('XUSDT', 85.0, 85.1, p['placed'] + 0.01)
    assert paper.positions['W']['XUSDT']['pending']
    paper.tick('XUSDT', 91.9, 92.0, p['placed'] + 1.2)
    assert not paper.positions['W']['XUSDT']['pending']
