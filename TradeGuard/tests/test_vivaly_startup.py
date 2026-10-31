"""History load after a scanner restart (27.10: ~5 min before entries could start)."""
import asyncio
import json
import numpy as np
from backend.vivaly.bars import BarStore, COLS, C
from backend.vivaly.config import Settings
from backend.vivaly import engine as engine_mod, feed as feed_mod, universe

NOW = 1_790_000_000 // 60 * 60


class Done(Exception):
    pass


def engine(tmp_path, monkeypatch, symbols, held=()):
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    store = BarStore(tmp_path / 'bars')
    s = Settings(entry_mode='scalp15', history_days=2, train_days=1, history_parallel=4)
    days = s.train_days + s.history_days + 2
    t = np.arange(NOW - days * 86400, NOW - 600, 60)        # the scanner was off for the last 10 minutes
    x = np.full((len(t), len(COLS)), np.nan)
    x[:, C['close']] = x[:, C['open']] = x[:, C['high']] = x[:, C['low']] = 1.0
    x[:, C['oi_value']] = 5.0
    for sym in symbols + list(held):
        store.write(sym, t, x)
    log = dict(rest=[], funding=[], running=0, most=0, order=[])

    class Feed:
        def now(self):
            return NOW + 5

        async def backfill_klines_archive(self, sym, day):
            raise AssertionError('whole days are there')

        async def backfill(self, sym, a, b):
            log['rest'].append((sym, a, b))
            tt = np.arange(a, b, 60)
            store.write(sym, tt, np.ones((len(tt), 4)), ('open', 'high', 'low', 'close'))

        async def backfill_funding(self, sym, start, end=None):
            log['running'] += 1
            log['most'] = max(log['most'], log['running'])
            await asyncio.sleep(0.01)                          # waits on the network
            log['running'] -= 1
            log['funding'].append((sym, start))

        async def backfill_metrics(self, sym, day, strict=False):
            raise AssertionError('open interest is there')

    class Real:
        state = dict(positions={h: {} for h in held})

    class Paper:
        def open_symbols(self):
            return set()

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.bars, e.feed, e.settings, e.real, e.paper = store, Feed(), s, Real(), Paper()
    e.universe, e.members, e.ready, e.rings, e.buffer = list(symbols), {}, set(), {}, {}
    e.backfill, e.past_failed, e.errors = dict(state='WAITING'), {}, {}

    async def deepen():
        raise Done
    e.deepen = deepen
    load = e.load_symbol

    async def logged(sym, *a, **k):
        log['order'].append(sym)                 # the order coins get a loading slot
        return await load(sym, *a, **k)
    e.load_symbol = logged
    return e, log, days


def run(e):
    try:
        asyncio.run(e.fill_history())
    except Done:
        pass


def test_restart_loads_coins_in_parallel_held_coins_first(tmp_path, monkeypatch):
    coins = ['AUSDT', 'BUSDT', 'CUSDT', 'DUSDT', 'ETHUSDT', 'FUSDT', 'BTCUSDT', 'GUSDT']
    e, log, days = engine(tmp_path, monkeypatch, coins, held=('ZUSDT',))
    run(e)
    assert e.ready == set(coins) | {'ZUSDT'} and e.backfill['state'] == 'READY' and e.backfill['current'] is None
    assert set(log['order'][:2]) == {'BTCUSDT', 'ETHUSDT'} and log['order'][2] == 'ZUSDT'   # real position: right after
    assert log['most'] == 4                                    # history_parallel coins at once
    # the 10 minutes the scanner was off: one REST range per coin (the last 2 minutes stay to the stream as before)
    assert all((a, b) == (NOW - 600, NOW - 120) for _, a, b in log['rest']) and len(log['rest']) == 9
    for sym in coins:
        ring = e.rings[sym]
        tt, xx = ring.view()
        assert np.isfinite(xx[tt < NOW - 120, C['close']]).all() and len(tt) >= 2 * 1440
    # funding: the whole window the first time, afterwards only since the last check
    assert {start for _, start in log['funding']} == {NOW - days * 86400}
    checked = json.loads((tmp_path / 'funding_checked.json').read_text())
    assert set(checked) == set(coins) | {'ZUSDT'}
    log['funding'].clear()
    e.ready.clear()
    run(e)
    assert {start for _, start in log['funding']} == {NOW + 5 - 86400}


def test_restart_takes_todays_saved_coin_list(tmp_path, monkeypatch):
    """The list of today depends on whole past days only: after a restart it is not computed again (27.10: ~500 REST
    calls, 2.4 min before the first coin's history)."""
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    monkeypatch.setattr(universe, 'PATH', tmp_path / 'universe_history.json')
    today = NOW // 86400
    subscribed = []

    class Feed:
        def now(self):
            return NOW

        async def candidates(self):
            raise AssertionError('no REST for a saved list')

        async def subscribe(self, symbols):
            subscribed.append(symbols)

    class Paper:
        def open_symbols(self):
            return set()

    class Real:
        state = dict(positions={'ZUSDT': {}})

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.feed, e.settings, e.paper, e.real = Feed(), Settings(), Paper(), Real()
    e.universe, e.rings, e.ready = [], {}, set()
    first = e.history_span()
    universe.save({d: ['AUSDT', 'BTCUSDT', 'ETHUSDT'] if d == today else ['OLDUSDT'] for d in range(first, today + 1)})
    asyncio.run(e.refresh_universe(reuse=True))
    assert e.universe == ['AUSDT', 'BTCUSDT', 'ETHUSDT'] and 'OLDUSDT' in e.members
    assert subscribed == [['AUSDT', 'BTCUSDT', 'ETHUSDT', 'ZUSDT']]
    # a day missing (first start of a new day): computed as before
    universe.save({today: ['AUSDT']})
    try:
        asyncio.run(e.refresh_universe(reuse=True))
        raise RuntimeError('should have asked the exchange')
    except AssertionError:
        pass


def test_rest_candles_weight_by_size(tmp_path):
    calls = []

    class F(feed_mod.Feed):
        def __init__(self):
            self.store, self.offset = BarStore(tmp_path), 0.0

        async def get(self, path, weight=1, **params):
            calls.append((weight, params['limit']))
            return []

    f = F()
    asyncio.run(f.backfill('XUSDT', NOW - 600, NOW))
    asyncio.run(f.backfill('XUSDT', NOW - 86400, NOW))
    assert calls == [(1, 10), (10, 1440)]
