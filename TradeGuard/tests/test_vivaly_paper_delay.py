"""Owner 6.11 06:13 PC: a paper limit fills only on quotes at least Settings.paper_limit_delay_s (1 s) after it was placed,
as a real limit reaches Binance only 0.9-1.9 s after the signal (AERO 6.11 03:14 PC: paper Y and W filled within 10 ms on a
sub-second wick, real missed). Real places the ladder rungs at the same time, not one by one."""
import asyncio

import numpy as np

from backend.vivaly import wick
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from test_vivaly_ladder import make_engine, placed
from test_vivaly_wick import engine as wick_engine


def test_default_delay_is_one_second():
    assert Settings().paper_limit_delay_s == 1.0


def test_ladder_rungs_do_not_fill_on_a_wick_inside_the_first_second():
    s, store, paper, sp, lv, quotes = placed()
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    p = paper.positions['Y']['XUSDT']
    placed_t = p['placed']
    paper.tick('XUSDT', 85.0, 85.1, placed_t + 0.01)             # the wick bottom 10 ms later: not at Binance yet
    assert p['pending'] and [r['state'] for r in p['rungs']] == ['wait'] * 3
    paper.tick('XUSDT', 95.0, 95.1, placed_t + 0.9)
    assert p['pending']
    paper.tick('XUSDT', 93.9, 94.0, placed_t + 1.0)              # 1 s later the price still trades at -6 %: filled
    assert not p['pending'] and [r['state'] for r in p['rungs']] == ['filled', 'wait', 'wait']


def test_ladder_wick_gone_after_one_second_is_a_miss():
    s, store, paper, sp, lv, quotes = placed()
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    p = paper.positions['Y']['XUSDT']
    paper.tick('XUSDT', 85.0, 85.1, p['placed'] + 0.01)
    paper.tick('XUSDT', 97.0, 97.1, p['placed'] + 1.5)           # bounced back before the orders arrived
    paper.tick('XUSDT', 97.0, 97.1, p['expires'] + 1)
    assert 'XUSDT' not in paper.positions['Y']


def test_zero_delay_keeps_the_old_instant_fill():
    s, store, paper, sp, lv, quotes = placed(Settings(paper_limit_delay_s=0))
    eng = make_engine(s, store, paper, lv, quotes)
    asyncio.run(Engine.enter_ladder(eng, lv.quote('XUSDT', 96.9, 666), 666))
    p = paper.positions['Y']['XUSDT']
    paper.tick('XUSDT', 85.0, 85.1, p['placed'] + 0.01)
    assert not p['pending'] and [r['state'] for r in p['rungs']] == ['filled'] * 3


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


def test_real_ladder_rungs_go_out_at_the_same_time(tmp_path, monkeypatch):
    import time
    from backend.vivaly import real as real_mod
    from test_vivaly_real import Fake
    fake = Fake()
    monkeypatch.setattr(real_mod, 'Client', lambda key, secret: fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: False)
    monkeypatch.setattr(real_mod.keystore, 'available', lambda: False)
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    sent = []
    call = fake.call

    async def slow(method, path, params=None, signed=True):
        if method == 'POST' and path == '/fapi/v1/order':
            sent.append(time.time())
        await asyncio.sleep(0.2)                 # every Binance answer takes 0.2 s
        return await call(method, path, params, signed)
    fake.call = slow

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=30, leverage=10, active_bots=1, strategy='ladder'))
        await r.arm(True)
        dec = dict(target='scalp15', strategy='ladder', no_take=True, hold_min=60, ref_t=600, t=time.time(), stop_pct=8.8)
        n = await r.enter_ladder('ABCUSDT', [dict(pct=6.0, level=94.0), dict(pct=8.0, level=92.0), dict(pct=10.0, level=90.0)], dec, 3)
        assert n == 3 and len(sent) == 3
        assert max(sent) - min(sent) < 0.1      # one by one they would be >= 0.2 s apart
    asyncio.run(go())
