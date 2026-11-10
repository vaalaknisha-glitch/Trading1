"""«Контр-пробой» (owner 1.11.2026): the rule, the filter ladder, the evaluator, paper K and the engine rounds."""
import asyncio
import json
import time
import numpy as np
import pytest
from backend.vivaly.bars import BarStore, COLS, C
from backend.vivaly.config import Settings
from backend.vivaly import contra, engine as engine_mod
from backend.vivaly.engine import Ring
from backend.vivaly.paper import Paper, Store

NOW = 1_790_000_000 // 60 * 60


def calm(n, price=100.0, seed=0):
    """Quiet minutes: a small random walk with a tiny range (an explosive minute is added by the tests)."""
    rng = np.random.default_rng(seed)
    t = NOW - n * 60 + 60 * np.arange(n)
    c = price * np.exp(np.cumsum(rng.normal(0, 0.0003, n)))
    x = np.full((n, len(COLS)), np.nan)
    o = np.r_[c[0], c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']] = np.maximum(o, c) * 1.0003
    x[:, C['low']] = np.minimum(o, c) * 0.9997
    x[:, C['volume']] = 10.0
    x[:, C['quote_volume']] = 10.0 * c
    x[:, C['taker_buy_quote']] = 5.0 * c
    x[:, C['trades']] = 20
    return t, x


def explode(x, i, up, size=0.08):
    """Minute i jumps `size` of the price up (or down): a wide candle closing far beyond the day's levels; the minutes
    after it go on from the new price."""
    c0 = x[i - 1, C['close']]
    k = (1 + size) if up else (1 - size)
    for col in ('open', 'high', 'low', 'close'):
        x[i + 1:, C[col]] *= k
    x[i, C['open']] = c0
    x[i, C['close']] = c0 * k
    x[i, C['high']] = max(x[i, C['open']], x[i, C['close']]) * 1.001
    x[i, C['low']] = min(x[i, C['open']], x[i, C['close']]) * 0.999
    x[i, C['quote_volume']] = 500.0 * c0
    x[i, C['taker_buy_quote']] = (400.0 if up else 100.0) * c0


def test_rolling_extrema_equal_the_naive_windows():
    rng = np.random.default_rng(3)
    a = rng.normal(size=500)
    a[[7, 120, 121, 300]] = np.nan
    for w in (1, 7, 60, 499, 500):
        got_max, got_min = contra.rolling_ext(a, w, np.fmax), contra.rolling_ext(a, w, np.fmin)
        for i in (0, 5, 6, 7, 8, 59, 60, 119, 122, 250, 499):
            win = a[max(0, i - w + 1):i + 1]
            assert np.isclose(got_max[i], np.nanmax(win), equal_nan=True) and np.isclose(got_min[i], np.nanmin(win), equal_nan=True)
    m = contra.rolling_mean(a, 10)
    assert np.isclose(m[50], np.nanmean(a[41:51]))


def test_explosive_minute_above_the_day_high_is_a_short_below_the_low_a_long():
    s = Settings(entry_mode='contra')
    t, x = calm(5 * 1440)
    i = len(x) - 1
    explode(x, i, up=True)
    got = contra.scan(t, x, s)
    k = list(got['at']).index(i)                                     # (the random walk may give a few more on other days)
    assert got['side'][k] == -1                                      # closed above the previous day's high -> SHORT
    f = dict(zip(contra.FEATURES, got['feats'][k]))
    assert f['side'] == -1 and f['break_1d_hi'] > 0 and f['minute_ret'] > 0.07 and f['s_minute'] < 0
    assert f['vol_1d_vs_7d'] > 1 and f['atr28_rel'] >= 1
    t, x = calm(5 * 1440)
    explode(x, i, up=False)
    got = contra.scan(t, x, s)
    assert got['side'][list(got['at']).index(i)] == 1                # below the previous day's low -> LONG
    # an explosive minute that stays inside yesterday's range is not a signal
    t, x = calm(5 * 1440)
    x[i - 600, C['high']] = x[i - 600, C['close']] * 1.5              # a huge wick earlier in the day: the levels are far
    explode(x, i, up=True, size=0.03)
    assert i not in contra.scan(t, x, s)['at']


def test_levels_are_measured_four_hours_before_the_signal():
    # the explosion itself must not lift the day high it is compared with: a second explosive minute 30 min after the first
    # still compares with the levels of 4 h before (both above the old high -> both SHORT; dedupe keeps one per hour)
    s = Settings(entry_mode='contra', contra_dedupe_min=10)
    t, x = calm(5 * 1440)
    i = len(x) - 40
    explode(x, i, up=True, size=0.05)
    explode(x, i + 30, up=True, size=0.05)
    got = contra.scan(t, x, s)
    at = list(got['at'])
    assert i in at and i + 30 in at and list(got['side'][[at.index(i), at.index(i + 30)]]) == [-1, -1]
    at60 = list(contra.scan(t, x, Settings(entry_mode='contra', contra_dedupe_min=60))['at'])
    assert i in at60 and i + 30 not in at60


def test_signal_features_use_only_the_past():
    s = Settings(entry_mode='contra')
    t, x = calm(5 * 1440)
    i = len(x) - 100
    explode(x, i, up=False)
    thr = contra.threshold(contra.atr_pct(x, 28), s)
    a = contra.scan(t, x, s, thr=thr)
    y = x.copy()
    y[i + 1:, C['close']] *= 1.3
    y[i + 1:, C['high']] *= 1.3
    y[i + 1:, C['quote_volume']] *= 5
    b = contra.scan(t, y, s, thr=thr)
    ka, kb = list(a['at']).index(i), list(b['at']).index(i)
    assert list(a['at'])[:ka + 1] == list(b['at'])[:kb + 1]
    assert np.allclose(a['feats'][ka], b['feats'][kb], equal_nan=True)


def test_outcome_is_net_of_costs_stop_or_close_after_the_hold():
    s = Settings(entry_mode='contra')
    cost = s.round_trip_cost() * 100
    t, x = calm(3000)
    i = 1000
    x[i + 1:i + 61, C['open']] = x[i + 1:i + 61, C['close']] = x[i, C['close']] * 1.02   # +2 % and flat
    x[i + 1:i + 61, C['high']] = x[i + 1:i + 61, C['low']] = x[i, C['close']] * 1.02
    assert np.isclose(contra.outcomes(x, [i], [1], s)[0], 2.0 - cost, atol=1e-6)
    assert np.isclose(contra.outcomes(x, [i], [-1], s)[0], -2.0 - cost, atol=1e-6)
    x[i + 5, C['low']] = x[i, C['close']] * 0.93                                           # the long's 5 % stop at minute 5
    assert np.isclose(contra.outcomes(x, [i], [1], s)[0], -5.0 - cost, atol=1e-6)
    x[i + 5, C['open']] = x[i, C['close']] * 0.90                                          # a gap through it: the open fills
    assert np.isclose(contra.outcomes(x, [i], [1], s)[0], -10.0 - cost, atol=1e-6)
    assert np.isnan(contra.outcomes(x, [len(x) - 10], [1], s)[0])                           # the path runs past the data


def test_filter_levels_and_ladder():
    s = Settings(entry_mode='contra')
    f = dict.fromkeys(contra.FEATURES, np.nan)
    f.update(atr15_pct=0.012, ret_4h=-0.12, vol_1d_vs_7d=2.5)
    row = np.array([f[k] for k in contra.FEATURES])
    assert all(contra.filter_ok(k, row, s) for k in contra.LEVELS)
    f.update(atr15_pct=0.005, ret_4h=0.05, vol_1d_vs_7d=1.2)
    row = np.array([f[k] for k in contra.FEATURES])
    assert contra.filter_ok('none', row, s) and not any(contra.filter_ok(k, row, s) for k in contra.LEVELS[1:])
    assert not contra.filter_ok('volume', np.full(len(contra.FEATURES), np.nan), s)      # unknown does not pass

    class Mem:
        def __init__(self):
            self.kv, self.events = {}, []

        def get(self, k, d=None):
            return self.kv.get(k, d)

        def set(self, k, v):
            self.kv[k] = json.loads(json.dumps(v, default=float))

        def event(self, k, b):
            self.events.append((k, b))
    live = contra.Live(Mem(), s)
    assert live.level_name() == 'none'
    live.ladder_tick(NOW, entries_window=5)                 # trades -> one step stricter
    assert live.level_name() == 'atr15'
    live.ladder_tick(NOW + 60, entries_window=5)            # only once an hour
    assert live.level_name() == 'atr15'
    live.ladder_tick(NOW + 3600, entries_window=3)
    live.ladder_tick(NOW + 7200, entries_window=3)
    live.ladder_tick(NOW + 3 * 3600, entries_window=9)       # the strictest level is the top
    assert live.level_name() == 'volume'
    live.ladder_tick(NOW + 4 * 3600, entries_window=0)       # none -> one step looser
    assert live.level_name() == 'move4h'
    live.ladder_tick(NOW + 5 * 3600, entries_window=1)       # between: stays
    assert live.level_name() == 'move4h'
    assert [e[0] for e in live.store.events] == ['CONTRA_FILTER'] * 4
    again = contra.Live(live.store, s)                       # the level survives a restart
    assert again.level_name() == 'move4h'


def test_live_signal_once_per_hour_from_the_ring():
    s = Settings(entry_mode='contra')
    store = type('S', (), {'get': lambda self, k, d=None: d, 'set': lambda self, k, v: None, 'event': lambda self, k, b: None})()
    live = contra.Live(store, s)
    t, x = calm(5 * 1440)
    ring = Ring(len(t) + 1440, t, x)
    assert live.signal('XUSDT', *ring.peek(), NOW) is None
    row = x[-1].copy()
    c0 = x[-1, C['close']]
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0, c0 * 1.08, c0 * 1.081, c0 * 0.999]
    ring.append(int(t[-1]) + 60, row)
    sig = live.signal('XUSDT', *ring.peek(), NOW + 60)
    assert sig and sig['side'] == 'SHORT' and sig['level'] == 'none' and sig['filters']['atr15_pct'] > 0
    ring.append(int(t[-1]) + 120, row)                        # the next explosive minute of the same hour: no second signal
    assert live.signal('XUSDT', *ring.peek(), NOW + 120) is None


def test_evaluator_champion_rule_is_honest():
    s = Settings(entry_mode='contra', contra_eval_min_fresh=50)
    rng = np.random.default_rng(1)
    n = 800
    feats = rng.normal(size=(n, len(contra.FEATURES)))
    net = 0.8 * feats[:, 0] + rng.normal(0, 0.5, n)          # the first feature predicts the result
    t = NOW - (n - np.arange(n)) * 600
    rows = dict(t=t, feats=feats, net=net)
    deploy, rep = contra.champion_step(rows, None, s, NOW)
    assert deploy and rep['reason'] == 'первый оценщик'
    old = dict(booster=contra.fit(feats[:400], net[:400]), since=float(t[400]), version='k1')
    deploy, rep = contra.champion_step(rows, old, s, NOW)       # a candidate learned before the fresh rows cannot beat a model as good
    assert rep['fresh'] == 400 and rep['new']['gap'] > 0.5 and rep['old']['gap'] > 0.5
    blind = dict(booster=contra.fit(rng.normal(size=(400, len(contra.FEATURES))), rng.normal(size=400)), since=float(t[400]), version='k1')
    deploy, rep = contra.champion_step(rows, blind, s, NOW)
    assert deploy and rep['reason'].startswith('новый сортирует')
    deploy, rep = contra.champion_step(rows, dict(old, since=float(t[-10])), s, NOW)
    assert not deploy and rep['reason'].startswith('рано судить')
    r = contra.ranking(contra.predict(old['booster'], feats[400:]), net[400:])
    assert r['top20'] > r['bottom20'] and r['taken'] > 0


def test_training_run_writes_the_report_and_a_model(tmp_path, monkeypatch):
    s = Settings(entry_mode='contra', contra_eval_days=7, contra_lookback_days=3, contra_min_minutes=500, contra_quantile=0.98)
    monkeypatch.setattr(contra, 'FOLDER', tmp_path / 'models')
    monkeypatch.setattr(contra, 'REPORT', tmp_path / 'contra_training.json')
    monkeypatch.setattr(contra, 'HISTORY', tmp_path / 'h.jsonl')
    monkeypatch.setattr(contra, 'LOCK', tmp_path / 'lock')
    monkeypatch.setattr(contra, 'HOME', tmp_path)
    store = BarStore(tmp_path / 'bars')
    days = {}
    for k in range(60):
        t, x = calm(10 * 1440, seed=k)
        rng = np.random.default_rng(100 + k)
        for i in sorted(rng.integers(3 * 1440, 10 * 1440 - 100, 9)):
            explode(x, int(i), up=bool(rng.integers(2)), size=0.05)
        store.write(f'C{k}USDT', t, x)
        days[f'C{k}USDT'] = set(range(NOW // 86400 - 12, NOW // 86400 + 1))
    monkeypatch.setattr(contra, 'training_members', lambda settings, now: days)
    rep = contra.run(s, store, NOW, log=lambda m: None)
    assert rep.get('error') is None and rep['result'] == 'new' and rep['signals'] >= contra.EVAL_MIN_ROWS
    assert contra.load()['version'] == 'k1'
    rep2 = contra.run(s, store, NOW + 60, log=lambda m: None)
    assert rep2['result'] == 'kept' and rep2['step']['reason'].startswith('рано судить')


def test_paper_has_one_account_k_and_drops_the_ai_books(tmp_path):
    store = Store(tmp_path / 'p.sqlite')
    store.set('positions', {'O7': {'AUSDT': dict(symbol='AUSDT')}, 'K': {}})
    p = Paper(store, Settings(entry_mode='contra'))
    assert set(p.accounts) == {'K', 'K2'} and set(p.positions) == {'K', 'K2'}
    a = p.accounts['K']
    assert (a.margin, a.leverage, a.max_positions) == (50.0, 5.0, 10)
    pos = p.open('K', 'XUSDT', 'LONG', 100.0, 100.0, 5.0, NOW, dict(target='contra', t=NOW))
    assert np.isclose(pos['stop_pct'], 5.0) and np.isclose(pos['be_trigger'], pos['entry'] * 1.003)   # owner 10.11: break-even at +0.3 % for every trade
    assert store.db.execute("SELECT count(*) FROM events WHERE kind='PAPER_DROPPED'").fetchone()[0] == 1


class Quotes(dict):
    pass


def make_engine(tmp_path, monkeypatch, coins):
    """An engine with rings of calm minutes, fake quotes and a fake real (no network)."""
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    s = Settings(entry_mode='contra')
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.settings = s
    e.store = Store(tmp_path / 'v.sqlite')
    e.paper = Paper(e.store, s)
    e.contra = contra.Live(e.store, s)
    e.universe, e.ready, e.rings, e.errors = list(coins), set(coins), {}, {}
    quotes = {}
    for sym in coins:
        t, x = calm(5 * 1440, seed=hash(sym) % 100)
        e.rings[sym] = Ring(len(t) + 1440, t, x)
        quotes[sym] = dict(bid=float(x[-1, C['close']]), ask=float(x[-1, C['close']]) * 1.0002, t=NOW)

    class Feed:
        def now(self):
            return NOW + 5

        async def rest_quotes(self, syms):
            return 0
    e.feed = Feed()
    e.feed.quotes = quotes

    class Real:
        armed = False
        state = dict(positions={})
        entered = []

        def free_slots(self):
            return 1

        async def enter(self, sym, side, stop, decision):
            self.entered.append((sym, side, stop, decision))
            return True

        async def ai_close(self, sym, reason):
            self.state['positions'].pop(sym)
            self.entered.append(('close', sym, reason))

        def error(self, exc):
            raise exc
    e.real = Real()
    e.ref = lambda sym, times: None
    e.last_round = e.last_exit = {}
    return e


def test_engine_round_enters_paper_and_real_and_closes_after_the_hold(tmp_path, monkeypatch):
    e = make_engine(tmp_path, monkeypatch, ['AUSDT', 'BUSDT', 'CUSDT'])
    boundary = NOW
    for sym in e.rings:
        assert e.rings[sym].last == boundary - 60
    row = e.rings['AUSDT'].x[e.rings['AUSDT'].n - 1].copy()
    c0 = row[C['close']]
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0, c0 * 0.92, c0 * 1.001, c0 * 0.919]
    e.rings['AUSDT'].x[e.rings['AUSDT'].n - 1] = row            # the last closed minute of A fell 8 %: LONG
    e.real.armed = True
    asyncio.run(e.enter_contra(boundary))
    r = e.last_round
    assert r['signals'] == 1 and [o['account'] for o in r['opened']] == ['K', 'K2', 'REAL']   # an 8 % jump: the spike passes
    p = e.paper.positions['K']['AUSDT']
    assert p['side'] == 'LONG' and p['stop_pct'] == 5.0 and p['decision']['target'] == 'contra' and p['decision']['level'] == 'none'
    assert p['decision']['spike_ok'] and p['decision']['spike_pct'] > 1.8 and e.paper.positions['K2']['AUSDT']['decision']['variant'] == 'spike'
    assert e.real.entered[0][:3] == ('AUSDT', 'LONG', 5.0) and e.real.entered[0][3]['target'] == 'contra' and e.real.entered[0][3]['variant'] == 'base'
    assert e.contra.recent[-1]['taken'] and e.contra.recent[-1]['taken2'] and e.contra.today['signals'] == 1 and e.contra.today['taken2'] == 1
    # the same minute again (restart): the coin's hour-long dedupe keeps a second entry away
    asyncio.run(e.enter_contra(boundary))
    assert e.last_round['signals'] == 0
    # exits: nothing before the hold, closed at market at minute 60 (paper and real)
    e.real.state['positions']['AUSDT'] = dict(symbol='AUSDT', side='LONG', opened=NOW, decision=dict(t=boundary, target='contra'))
    asyncio.run(e.exits_contra(boundary + 59 * 60))
    assert 'AUSDT' in e.paper.positions['K'] and not e.last_exit['decisions']
    asyncio.run(e.exits_contra(boundary + 60 * 60))
    assert 'AUSDT' not in e.paper.positions['K'] and e.store.trades('K')[0]['reason'] == 'TIME_60'
    assert ('close', 'AUSDT', 'TIME_60') in e.real.entered and not e.real.state['positions']


def test_engine_round_without_the_spike_enters_k_only_and_real_by_its_variant(tmp_path, monkeypatch):
    # owner 1.11: a slow run before the explosive minute: K enters, K2 does not; real «с фильтром» skips it, «стандартный» enters
    e = make_engine(tmp_path, monkeypatch, ['AUSDT', 'BUSDT', 'CUSDT'])
    boundary = NOW
    ring = e.rings['AUSDT']
    hi = float(np.nanmax(ring.x[ring.n - 1 - 1700:ring.n - 6, C['high']]))   # the previous day's high
    c0 = hi * 1.002                                             # the signal minute closes just above it
    for k in range(5, 0, -1):                                   # five calm minutes of +0.1 % each before the signal minute
        row = ring.x[ring.n - 1 - k]
        lvl = c0 * (1 - 0.001 * k)
        row[[C['open'], C['close'], C['high'], C['low']]] = [lvl, lvl, lvl * 1.0003, lvl * 0.9997]
    row = ring.x[ring.n - 1].copy()
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0 * 0.999, c0, c0 * 1.04, c0 * 0.96]   # wide minute, run +0.5 % only
    ring.x[ring.n - 1] = row
    e.real.armed = True
    e.real.limits = type('L', (), {'entry_variant': 'spike'})()
    asyncio.run(e.enter_contra(boundary))
    r = e.last_round
    assert r['signals'] == 1 and [o['account'] for o in r['opened']] == ['K'] and not e.real.entered
    assert r['candidates'][0]['taken'] and not r['candidates'][0]['taken2'] and 'рывок' in r['candidates'][0]['why2']
    assert 'AUSDT' not in e.paper.positions['K2'] and e.contra.recent[-1]['why2'].startswith('рывок')
    (tmp_path / 'b').mkdir()
    e2 = make_engine(tmp_path / 'b', monkeypatch, ['AUSDT', 'BUSDT', 'CUSDT'])
    e2.rings['AUSDT'].x[:] = ring.x
    e2.real.armed = True
    e2.real.limits = type('L', (), {'entry_variant': 'base'})()
    asyncio.run(e2.enter_contra(boundary))
    assert [o['account'] for o in e2.last_round['opened']] == ['K', 'REAL'] and e2.real.entered[0][3]['variant'] == 'base'


def test_engine_round_skips_by_filter_and_evaluator(tmp_path, monkeypatch):
    e = make_engine(tmp_path, monkeypatch, ['AUSDT'])
    e.contra.ladder['level'] = 3                                  # the strictest filter: the day's turnover x2 of the week
    ring = e.rings['AUSDT']
    row = ring.x[ring.n - 1].copy()
    c0 = row[C['close']]
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0, c0 * 1.08, c0 * 1.081, c0 * 0.999]
    ring.x[ring.n - 1] = row
    asyncio.run(e.enter_contra(NOW))
    assert e.last_round['signals'] == 1 and not e.last_round['opened']
    assert e.contra.recent[-1]['why'].startswith('фильтр')
    # the evaluator says no
    e.contra.ladder['level'] = 0
    e.contra.last_signal.clear()

    class Bad:
        def predict(self, f, num_threads=1):
            return np.full(len(f), -0.5)
    e.contra.model = dict(id='x', version='k1', booster=Bad(), since=NOW, trained=NOW, rows=1)
    e.contra.model_stamp = None
    monkeypatch.setattr(contra, 'load', lambda: e.contra.model)
    monkeypatch.setattr(contra.Live, 'load_model', lambda self: None)
    asyncio.run(e.enter_contra(NOW))
    assert e.last_round['signals'] == 1 and not e.last_round['opened'] and e.contra.recent[-1]['why'].startswith('оценщик')
    assert e.contra.recent[-1]['eval_pct'] == -0.5


def test_real_adopts_with_the_rule_target_and_fixed_stop(tmp_path, monkeypatch):
    from backend.vivaly import real as real_mod
    monkeypatch.setattr(real_mod, 'HOME', tmp_path)
    s = Settings(entry_mode='contra')
    r = real_mod.Real(s, tmp_path / 'real.sqlite')
    assert r.since is not None and real_mod.Real(s, tmp_path / 'real.sqlite').since == r.since
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.settings = s
    assert e.adopt_stop_pct('ANYUSDT') == 5.0
    r.stop_hint = e.adopt_stop_pct
    assert r.adopt_stop_pct('ANYUSDT', 100.0, dict(liquidationPrice=0)) == 5.0
    assert r.adopt_stop_pct('ANYUSDT', 100.0, dict(liquidationPrice=97)) == pytest.approx(2.4)


def test_spike_of_a_signal_is_the_run_before_the_entry():
    # owner 1.11: K2 and real «с фильтром» take a signal only when the price ran >= contra_min_spike_pct % in the breakout's
    # direction over the last contra_spike_min minutes; K takes every signal, so the scanner reports the spike, not filters
    s = Settings(entry_mode='contra', contra_min_spike_pct=1.8, contra_spike_min=5)
    t, x = calm(5 * 1440)
    i = len(x) - 100
    explode(x, i, up=True, size=0.05)                    # a 5 % jump in one minute: the run is the signal minute itself
    got = contra.scan(t, x, s)
    k = list(got['at']).index(i)
    assert got['spike'][k] == pytest.approx(5.0, abs=0.1) and contra.spike_ok(x, [i], [-1], s)[0]
    y = x.copy()                                         # a 3 % rise spread over 10 minutes: only +1.5 % in the last 5
    for k in range(10):
        y[i - 9 + k:, C["close"]] = x[i - 10, C["close"]] * (1 + 0.03 * (k + 1) / 10)
        for col in ('open', 'high', 'low'):
            y[i - 9 + k, C[col]] = y[i - 9 + k, C['close']]
    y[i, C['high']] *= 1.001
    sp = contra.spike_pct(y, [i], [-1], 5)[0]
    assert 0 < sp < 1.8
    assert not contra.spike_ok(y, [i], [-1], s)[0]
    assert contra.spike_ok(y, [i], [-1], Settings(entry_mode='contra', contra_min_spike_pct=0))[0]
    # the live scanner reports the spike with the signal: a slow run (+1.5 % in 5 min) -> spike_ok False, a jump -> True
    store = type('S', (), {'get': lambda self, k, d=None: d, 'set': lambda self, k, v: None, 'event': lambda self, k, b: None})()
    live = contra.Live(store, s)
    t, x = calm(5 * 1440)
    ring = Ring(len(t) + 1440, t, x)
    c0 = x[-1, C['close']]
    for k in range(1, 6):                                # five minutes of +0.2 % each: ATR stays small, no signal yet
        row = x[-1].copy()
        row[[C['open'], C['close'], C['high'], C['low']]] = [c0 * (1 + 0.002 * (k - 1)), c0 * (1 + 0.002 * k), c0 * (1 + 0.002 * k) * 1.0005, c0 * (1 + 0.002 * (k - 1)) * 0.9995]
        ring.append(int(t[-1]) + 60 * k, row)
    row = x[-1].copy()                                   # an explosive minute closing 1.5 % above the old price
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0 * 1.01, c0 * 1.015, c0 * 1.06, c0 * 0.97]
    ring.append(int(t[-1]) + 360, row)
    sig = live.signal('XUSDT', *ring.peek(), NOW + 360)
    assert sig and sig['side'] == 'SHORT' and 1.0 < sig['spike_pct'] < 1.8 and not sig['spike_ok']
    row = x[-1].copy()
    row[[C['open'], C['close'], C['high'], C['low']]] = [c0 * 1.015, c0 * 1.08, c0 * 1.081, c0 * 1.014]
    ring.append(int(t[-1]) + 420, row)
    live2 = contra.Live(store, s)                        # a fresh scanner (the hour of the first is taken): the +8 % jump passes
    sig = live2.signal('XUSDT', *ring.peek(), NOW + 420)
    assert sig and sig['spike_pct'] > 1.8 and sig['spike_ok']


def test_default_mode_is_the_ai_and_paper_drops_the_books_of_k(tmp_path):
    """Owner 1.11 (13:02 PC): the AI is back, «Контр-пробой» conserved; the open trades of K / K2 are not booked any more."""
    s = Settings()
    assert s.scalp() and not s.contra()
    store = Store(tmp_path / 'p.sqlite')
    store.set('positions', {'K': {'AUSDT': dict(symbol='AUSDT')}, 'K2': {}, 'S7': {'BUSDT': dict(symbol='BUSDT')}})
    p = Paper(store, s)        # owner 2.11 «1 к 3»: the AI's account is S7 (no evaluator)
    assert 'K' not in p.accounts and 'K2' not in p.positions and p.positions['S7'] == {'BUSDT': dict(symbol='BUSDT')}
    assert store.db.execute("SELECT count(*) FROM events WHERE kind='PAPER_DROPPED'").fetchone()[0] == 1
