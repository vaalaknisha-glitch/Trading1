import json
import numpy as np
import pytest
from backend.vivaly.bars import BarStore, COLS, C, fill
from backend.vivaly.config import Settings, STOP_GRID_PCT
from vivaly_defaults import OLD, defaults
from backend.vivaly import features, indicators, labels
from backend.vivaly.paper import Paper, Store
from backend.vivaly.engine import Ring


@pytest.fixture(autouse=True)
def goals_mode():
    """These tests cover the entry / exit goals, switched off by «Скальп 15» (owner 28.10): run them in 'goals' mode, with
    the rules before the owner's 1.11 plan (vivaly_defaults.OLD)."""
    with defaults(dict(OLD, entry_mode='goals'), real_pause=900):
        yield


def walk(n=12000, seed=1):
    rng = np.random.default_rng(seed)
    t = 1_790_000_000 // 86400 * 86400 + 60 * np.arange(n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    x = np.full((n, len(COLS)), np.nan)
    o = np.r_[c[0], c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']] = np.maximum(o, c) * (1 + rng.uniform(0, 0.0008, n))
    x[:, C['low']] = np.minimum(o, c) * (1 - rng.uniform(0, 0.0008, n))
    x[:, C['volume']] = rng.uniform(10, 100, n)
    x[:, C['quote_volume']] = x[:, C['volume']] * c
    x[:, C['trades']] = rng.integers(10, 200, n)
    x[:, C['taker_buy_quote']] = x[:, C['quote_volume']] * rng.uniform(0.3, 0.7, n)
    x[:, C['taker_buy_base']] = x[:, C['taker_buy_quote']] / c
    return t, x


def test_features_are_causal_and_many():
    t, x = walk()
    at = np.arange(3000, len(t), 97)
    names, full = features.compute(t, x, at)
    assert len(names) > 400
    k = at[20]
    _, cut = features.compute(t[:k + 1], x[:k + 1], [k])
    both = np.isfinite(full[20]) | np.isfinite(cut[0])
    assert np.allclose(full[20][both], cut[0][both], rtol=1e-4, atol=1e-6, equal_nan=True)
    candle = [i for i, n in enumerate(names) if n.startswith('m5_')]
    assert np.isfinite(full[-1, candle]).mean() > 0.95


def test_future_does_not_leak_into_features():
    t, x = walk()
    at = [6000]
    _, a = features.compute(t, x, at)
    y = x.copy()
    y[6001:, C['close']] *= 1.5
    y[6001:, C['high']] *= 1.5
    _, b = features.compute(t, y, at)
    assert np.allclose(a, b, equal_nan=True)


def test_level_features_owner_29_10():
    # 27 lv_ features (levels, round numbers, volume, sessions): causal, filled after a week of minutes, fast week max
    t, x = walk(8 * 1440 + 500, seed=4)
    at = np.arange(8 * 1440, len(t), 37)
    names, full = features.compute(t, x, at)
    lv = [i for i, n in enumerate(names) if n.startswith('lv_')]
    assert len(lv) == 27 and 'lv_week_hi' in names and 'lv_session_min' in names
    assert np.isfinite(full[:, lv]).mean() > 0.9
    k = at[5]
    _, cut = features.compute(t[:k + 1], x[:k + 1], [k])
    assert np.allclose(full[5, lv], cut[0, lv], rtol=1e-4, atol=1e-6, equal_nan=True)
    h = x[:, C['high']].copy()
    h[100] = np.nan
    for n in (5, 1440):
        assert np.array_equal(indicators.rmax(h, n), indicators._window(h, n, np.max), equal_nan=True)
        assert np.array_equal(indicators.rmin(h, n), indicators._window(h, n, np.min), equal_nan=True)


def test_rolling_max_min_equal_the_plain_window():
    """owner 30.10 (CPU): the fast rmax / rmin give the very same numbers as np.max / np.min over each window."""
    rng = np.random.default_rng(3)
    for size, n in ((1, 1), (5, 5), (5, 6), (50, 1), (50, 2), (300, 7), (300, 14), (3000, 100), (3000, 1440)):
        v = rng.normal(size=size)
        v[rng.random(size) < 0.02] = np.nan
        v[rng.random(size) < 0.2] = 0.0
        v[rng.random(size) < 0.005] = np.inf
        v[rng.random(size) < 0.005] = -np.inf
        assert np.array_equal(indicators.rmax(v, n), indicators._window(v, n, np.max), equal_nan=True)
        assert np.array_equal(indicators.rmin(v, n), indicators._window(v, n, np.min), equal_nan=True)


def flat_path(prices, highs=None, lows=None):
    c = np.asarray(prices, dtype=float)
    return (np.asarray(highs if highs is not None else c, dtype=float), np.asarray(lows if lows is not None else c, dtype=float), c)


def test_simulate_stop_breakeven_horizon():
    # long from 100, stop 99, BE trigger 101 -> stop to 100.2
    h, l, c = flat_path([100, 100.5, 101.5, 100.1, 100.3], lows=[100, 100.4, 101, 100.0, 100.3])
    m, price, reason = labels.simulate(h, l, c, np.array([0]), [100], [99], [101], [100.2], [1], 4)
    assert reason[0] == 2 and price[0] == pytest.approx(100.2) and m[0] == 3
    h, l, c = flat_path([100, 99.5, 98.9, 103], lows=[100, 99.5, 98.9, 103])
    m, price, reason = labels.simulate(h, l, c, np.array([0]), [100], [99], [101], [100.2], [1], 3)
    assert reason[0] == 1 and price[0] == 99
    # same minute touches stop and trigger: stop first
    h, l, c = flat_path([100, 100, 100], highs=[100, 101.5, 100], lows=[100, 98.5, 100])
    _, _, reason = labels.simulate(h, l, c, np.array([0]), [100], [99], [101], [100.2], [1], 2)
    assert reason[0] == 1
    # short mirror
    h, l, c = flat_path([100, 100.5, 101.2], highs=[100, 100.5, 101.2])
    _, price, reason = labels.simulate(h, l, c, np.array([0]), [100], [101], [99], [99.8], [-1], 2)
    assert reason[0] == 1 and price[0] == 101
    # path too short
    m, _, _ = labels.simulate(h, l, c, np.array([1]), [100], [99], [101], [100.2], [1], 5)
    assert m[0] == -1


def test_funding_sign():
    t = np.arange(0, 600, 60) + 28800 - 120
    rate = np.full(len(t), np.nan)
    rate[2] = 0.001                      # settled at 08:00 (the paid rate, as /fapi/v1/fundingRate gives it)
    paid_long = labels.funding_paid(t, rate, np.array([0]), np.array([5]), 1.0)
    assert paid_long[0] == pytest.approx(0.001)
    assert labels.funding_paid(t, rate, np.array([0]), np.array([5]), -1.0)[0] == pytest.approx(-0.001)


def test_entry_labels_costs():
    t, x = walk(3000)
    lab, held = labels.entry_labels(t, fill(x), np.array([100, 200]), STOP_GRID_PCT, Settings())
    assert lab['LONG'].shape == (2, len(STOP_GRID_PCT))
    # a stop exit loses at least the stop distance plus costs
    s = Settings()
    assert np.nanmin(lab['LONG']) >= -(max(STOP_GRID_PCT) + 100 * s.round_trip_cost() + 1)


@pytest.fixture
def paper(tmp_path):
    return Paper(Store(tmp_path / 'p.sqlite'), Settings())


def test_paper_open_close_and_pause(paper):
    p = paper.open('A', 'XUSDT', 'LONG', 100, 100.01, 1.0, 1000, {})
    assert p and p['qty'] == pytest.approx(100 / p['entry'])
    assert paper.open('A', 'XUSDT', 'LONG', 100, 100.01, 1.0, 1001, {}) is None  # one trade per coin
    closed = paper.tick('XUSDT', 98.9, 99.0, 1100)
    assert closed[0]['reason'] == 'STOP' and closed[0]['pnl'] < -1
    # owner 27.10: no 1 h loss pause on paper, 15 min after any close
    assert paper.paused('A', 'XUSDT', 1100 + 890)
    assert paper.open('A', 'XUSDT', 'LONG', 100, 100.01, 1.0, 1100 + 890, {}) is None
    assert paper.open('A', 'XUSDT', 'LONG', 100, 100.01, 1.0, 1100 + 910, {}) is not None


def test_paper_close_all_at_market(paper):
    paper.open('A', 'XUSDT', 'SHORT', 100, 100.01, 4.5, 1000, {})
    paper.open('B', 'XUSDT', 'SHORT', 100, 100.01, 4.5, 1000, {})
    paper.open('A', 'YUSDT', 'LONG', 50, 50.01, 4.5, 1000, {})
    closed = paper.close_all({'XUSDT': (99.0, 99.02)}, 2000)
    assert len(closed) == 2 and all(t['reason'] == 'MANUAL_CLOSE' for t in closed)
    assert closed[0]['exit'] == pytest.approx(99.02 * (1 + paper.settings.slippage))   # short buys at the ask
    assert paper.open_symbols() == {'YUSDT'}                                            # no price: left open
    assert paper.paused('A', 'XUSDT', 2001) and not paper.paused('A', 'XUSDT', 2000 + 901)   # 15 min after any close


def test_paper_breakeven_is_zero_after_costs(paper):
    p = paper.open('A', 'YUSDT', 'LONG', 100, 100, 1.0, 0, {})
    d = 0
    paper.tick('YUSDT', p['be_trigger'] + 0.01, p['be_trigger'] + 0.02, d + 10)
    assert not p['be_on'] and p['stop'] < 100      # owner 19.11: paper no longer jumps to break-even by itself
    p['stop'], p['be_on'] = p['be_stop'], True     # a strategy that sets its own break-even (ladder, a future rule)
    t = paper.tick('YUSDT', p['be_stop'] - 1e-9, p['be_stop'], d + 20)[0]
    # within one slippage (+0.01) of 0 on 100 USDT: the break-even stop also covers the entry slippage again
    assert t['reason'] == 'BREAKEVEN' and abs(t['pnl']) < 100 * paper.settings.slippage + 0.01


def test_paper_limits_and_liquidation(paper):
    s = paper.settings
    for i in range(10):
        assert paper.open('B', f'C{i}USDT', 'SHORT', 10, 10.001, 2.0, 0, {})
    assert paper.can_open('B', 'ZZUSDT', 2.0, 0) == 'max positions'
    paper.accounts['B'].leverage = 20
    paper.positions['B'].clear()
    assert paper.can_open('B', 'ZZUSDT', 7.0, 0) == 'stop beyond liquidation'
    assert paper.can_open('B', 'ZZUSDT', 2.0, 0) is None


def test_paper_funding(paper):
    paper.open('A', 'FUSDT', 'LONG', 100, 100, 2.0, 0, {})
    paper.funding('FUSDT', 0.0001, 100, 10)
    assert paper.positions['A']['FUSDT']['funding'] == pytest.approx(-0.0001 * paper.positions['A']['FUSDT']['qty'] * 100)


def test_ring_keeps_grid():
    t = 60 * np.arange(10)
    ring = Ring(8, t, np.ones((10, len(COLS))))
    ring.append(600, np.ones(len(COLS)))
    ring.append(780, np.ones(len(COLS)))   # two minutes missing -> NaN rows
    tt, xx = ring.view()
    assert len(tt) == 8 and np.all(np.diff(tt) == 60) and np.isnan(xx[-2, 0]) and np.isnan(xx[-3, 0])


def test_bar_store_merge(tmp_path):
    st = BarStore(tmp_path)
    t = 86400 * 100 + 60 * np.arange(5)
    st.write('AUSDT', t, np.arange(5.0)[:, None], ('close',))
    st.write('AUSDT', t[2:], np.c_[np.full(3, np.nan), np.full(3, 7.0)], ('close', 'oi_value'))
    tt, x = st.load('AUSDT', int(t[0]), int(t[-1]) + 60)
    assert list(x[:, C['close']]) == [0, 1, 2, 3, 4] and np.isnan(x[0, C['oi_value']]) and x[3, C['oi_value']] == 7


def test_metrics_row_with_empty_field_is_skipped(tmp_path, monkeypatch):
    import asyncio, io, zipfile
    from backend.vivaly import feed as feed_mod
    import time
    day = 1790000000 // 86400
    date = time.strftime('%Y-%m-%d', time.gmtime(day * 86400))
    rows = ['create_time,symbol,sum_open_interest,sum_open_interest_value,a,top,glob']
    for i in range(288):
        rows.append(f'{date} {i // 12:02d}:{i % 12 * 5:02d}:00,X,1,{100 + i},1,1.5,2.0')
    rows[10] = rows[10].replace(',1.5,', ',,')  # Binance sometimes leaves a field empty
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('m.csv', '\n'.join(rows))

    class Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def get(self, url):
            return type('R', (), {'status_code': 200, 'content': buf.getvalue()})()

    monkeypatch.setattr(feed_mod.httpx, 'AsyncClient', Client)
    store = BarStore(tmp_path)
    f = feed_mod.Feed.__new__(feed_mod.Feed)
    f.store = store
    assert asyncio.run(f.backfill_metrics('XUSDT', day))
    _, x = store.load('XUSDT', day * 86400, (day + 1) * 86400)
    assert np.isfinite(x[:, C['oi_value']]).sum() == 287


def test_exit_paths_and_first_close():
    from backend.vivaly import train
    t, x = walk(3000, seed=3)
    s = Settings()
    trades = (np.array([100, 900, 2000]), np.array([1.0, -1.0, 1.0]), np.array([0.6, 2.0, 1.3]))
    p, st, tid, now, rule, mins = labels.exit_paths(t, x, trades, s, step=5)
    assert len(rule) == 3 and np.isfinite(rule).all() and (mins > 0).all()
    for n in range(3):
        k = p[tid == n] - trades[0][n]
        assert (k % 5 == 0).all() and (np.diff(k) > 0).all() and k.min() == 5
        e = x[trades[0][n], C['close']]
        assert now[tid == n] == pytest.approx(trades[1][n] * (x[p[tid == n], C['close']] / e - 1) * 100)

    class Always:
        def __init__(self, v):
            self.v = v

        def predict(self, X, num_threads=1):
            return np.full(len(X), self.v)

    test = ([], [st], tid, now, rule, mins, trades[0])
    every = np.ones(3, bool)
    hold = train.evaluate_exit(np.full(len(tid), 5.0), test, every, s, threshold=0.5)
    assert hold['closes'] == 0 and hold['total'] == pytest.approx(rule.sum(), abs=1e-3)
    cut = train.evaluate_exit(np.full(len(tid), -5.0), test, every, s, threshold=0.5)
    first = [now[np.flatnonzero(tid == n)[0]] for n in range(3)]
    assert cut['closes'] == 3 and cut['total'] == pytest.approx(sum(first), abs=1e-3)
    # closing at the first check frees the slot: the time cost is only 5 minutes per trade
    assert cut['value'] == pytest.approx(sum(first) - 3 * s.hold_cost_pct_per_h * 5 / 60, abs=1e-3)
    assert train.evaluate_exit(None, test, every, s)['total'] == pytest.approx(rule.sum(), abs=1e-3)


def test_exit_target_is_hold_to_the_end_of_the_trade():
    """exit_targets(): holding on is worth the rule result of the whole trade minus the result now, minus the time
    cost until the trade ends (owner 26.10: the old 4 h target made the AI close nearly every trade at the first
    check)."""
    from backend.vivaly import train
    t, x = walk(3000, seed=3)
    s = Settings()
    trades = (np.array([100, 900, 2000]), np.array([1.0, -1.0, 1.0]), np.array([0.6, 2.0, 1.3]))
    p, st, tid, now, rule, mins = labels.exit_paths(t, x, trades, s, step=5)
    paths = ([], [st], tid, now, rule, mins, trades[0])
    y0 = train.exit_targets(paths, lam=0.0)
    assert y0 == pytest.approx(rule[tid] - now)
    hours = st[:, train.STATE.index('pos_hours')]
    y1 = train.exit_targets(paths, lam=0.3)
    assert y1 == pytest.approx(y0 - 0.3 * (mins[tid] / 60 - hours))
    assert (y1 <= y0 + 1e-9).all()
    # goal "next 60 minutes": the checkpoint 60 minutes ahead in the same trade, else the trade's end
    y60 = train.exit_targets(paths, lam=0.0, horizon=60)
    for j in range(len(tid)):
        k = j + 12
        expect = now[k] - now[j] if k < len(tid) and tid[k] == tid[j] else rule[tid[j]] - now[j]
        assert y60[j] == pytest.approx(expect)


def test_live_exit_goal_is_the_best_mean_check(tmp_path):
    """Owner 27.10: the live exit goal is picked by the mean CHECK (unseen half) over the last trainings, not by the
    half its threshold was fitted on; goals the bot cannot run (live=False) and old reports keyed by loss function are
    ignored; trailing goals compete too (owner 27.10, step 2)."""
    from backend.vivaly import train
    hist = tmp_path / 'training_history.jsonl'
    rows = [dict(exit_scores=dict(objectives=dict(l2=dict(check=dict(value=99.0))))),            # before #122
            dict(result='no exit test'),
            dict(exit_scores=dict(objectives=dict(whole=dict(check=dict(value=200.0, trades=100)),
                                                  h15=dict(check=dict(value=-50.0, trades=100)),
                                                  trail_keep_profit=dict(check=dict(value=999.0, trades=100)))))]
    hist.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf8')
    past = train.past_exit_checks(path=hist)
    assert past == {'whole': [(200.0, 100)], 'h15': [(-50.0, 100)], 'trail_keep_profit': [(999.0, 100)]}
    goals = dict(whole=dict(live=True, check=dict(value=0.0, trades=100), choice=dict(value=800.0)),
                 h15=dict(live=True, check=dict(value=10.0, trades=100), choice=dict(value=1800.0)),
                 h60=dict(live=False, check=dict(value=5000.0, trades=100), choice=dict(value=9000.0)))
    pick = train.pick_exit_goal(goals, past)
    assert pick['goal'] == 'whole' and pick['runs'] == 2
    assert pick['mean'] == {'whole': 1.0, 'h15': -0.2}                         # per check trade: 200 / 200
    goals['trail_keep_profit'] = dict(live=True, check=dict(value=1.0, trades=100), choice=dict(value=0.0))
    assert train.pick_exit_goal(goals, past)['goal'] == 'trail_keep_profit'     # (999 + 1) / 200 = 5
    del goals['trail_keep_profit']
    # audit 27.10: a small check now (bot trades) is not outvoted by a big old one: per trade, not a mean of sums
    small = dict(whole=dict(live=True, check=dict(value=-20.0, trades=10)), h15=dict(live=True, check=dict(value=30.0, trades=10)))
    big = {'whole': [(1000.0, 1000)], 'h15': [(900.0, 1000)]}
    assert train.pick_exit_goal(small, big)['mean'] == {'whole': pytest.approx(0.9703, abs=1e-4), 'h15': pytest.approx(0.9208, abs=1e-4)}
    assert train.past_exit_checks(path=tmp_path / 'none.jsonl') == {}
    # audit P4: the rule (no exit AI) competes with its own check, and wins when its mean check is best
    rows.append(dict(exit_scores=dict(rule=dict(value=600.0, trades=100),
                                      objectives=dict(whole=dict(check=dict(value=100.0, trades=100))))))
    hist.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf8')
    past = train.past_exit_checks(path=hist)
    assert past['rule'] == [(600.0, 100)] and past['whole'] == [(100.0, 100), (200.0, 100)]
    pick = train.pick_exit_goal(goals, past, rule=dict(value=300.0, trades=100))
    assert pick['goal'] == train.RULE_GOAL and pick['mean']['rule'] == 4.5
    # a threshold of 0.0 is a choice, not "missing" (it fell back to the 0.3 default)
    assert train.first_set(None, 0.0, 0.3) == 0.0 and train.first_set(None, None) is None


def test_trailing_stop_replay_matches_the_rule_and_locks_profit():
    """trail_sim(): without a trailing stop it replays the stop / break-even labels; a trailing stop exits at the best
    price minus the distance; "after profit" never trails below break-even (owner 27.10: AI trailing goals)."""
    from backend.vivaly import train
    t, x = walk(4000, seed=5)
    s = Settings(exit_trade_min=240)
    trades = (np.array([100, 900, 2000, 3000]), np.array([1.0, -1.0, 1.0, -1.0]), np.array([0.6, 2.0, 1.3, 0.4]))
    p, st, tid, now, rule, mins = labels.exit_paths(t, x, trades, s, step=5)
    paths = ([], [st], tid, now, rule, mins, trades[0])
    win = labels.trade_windows(x, trades, s)
    assert train.trail_shift(win, paths, s) == pytest.approx(np.zeros(4), abs=1e-6)   # no gaps in walk()
    # a path that rises 1 % then falls 3 %: trailing 0.4 % exits near +0.6 %, the rule waits for break-even
    w = np.zeros((1, 60, 3), np.float32)
    up = np.r_[np.linspace(0, 0.01, 20), np.linspace(0.01, -0.02, 40)]
    w[0, :, 0], w[0, :, 1], w[0, :, 2] = up + 0.0005, up - 0.0005, up
    one = lambda trail, only, stop=-0.03: labels.trail_sim(w, np.array([0]), np.array([0]), np.array([-np.inf]),
                                                         np.array([stop]), 0.05, 0.002, trail, only)[0][0]
    assert one(0.004, True) == pytest.approx(0.0105 - 0.004, abs=0.0006)
    assert one(np.inf, False) == pytest.approx(up[-1], abs=1e-6)                  # no trailing: held to the end
    assert one(0.02, False) == pytest.approx(0.0105 - 0.02, abs=0.0006)          # from the entry: may lock a loss
    assert one(0.02, True) == pytest.approx(up[-1], abs=1e-6)                     # after profit: never below break-even
    # the AI closing at its first check closes at that minute's close
    res, end = labels.trail_sim(w, np.array([0]), np.array([0]), np.array([-np.inf]), np.array([-0.03]), 0.05, 0.002,
                                np.inf, False, decide=lambda live, m: (np.ones(len(live), bool), np.full(len(live), np.nan)))
    assert end[0] == 5 and res[0] == pytest.approx(up[4])


def test_exit_ai_checks_every_minute_first_and_fills_a_late_trail_at_the_close():
    """Owner 27.10 (GRASS: +2.2 % in the first 5 minutes, the 5-minute check then set a 0.3 % trail already past the
    price and the bot closed at -0.42 %): checkpoints every minute up to EXIT_FAST, then every EXIT_STEP; a trailing
    stop moved past the minute's close is filled at that close (at market, like the bot), not at its level."""
    from backend.vivaly import train
    k = labels.checkpoint_minutes(48, 5, 30)
    assert list(k) == list(range(1, 30)) + [30, 35, 40, 45]
    assert list(labels.checkpoint_index(k, 5, 30)) == list(range(len(k)))
    assert list(labels.checkpoint_minutes(23, 5)) == [5, 10, 15, 20]
    assert list(labels.checkpoint_index(np.array([5, 10, 15]), 5)) == [0, 1, 2]
    assert labels.is_checkpoint(7, 5, 30) and not labels.is_checkpoint(32, 5, 30) and labels.is_checkpoint(35, 5, 30)
    assert train.EXIT_FAST >= train.EXIT_STEP and train.EXIT_FAST % train.EXIT_STEP == 0
    # a short: +2.2 % by minute 3, back to -0.4 % at minute 5, then on down to -2 %
    path = np.r_[0.008, 0.016, 0.022, 0.01, -0.004, np.linspace(-0.006, -0.02, 55)]
    w = np.zeros((1, 60, 3), np.float32)
    w[0, :, 0], w[0, :, 1], w[0, :, 2] = path + 0.0005, path - 0.0005, path
    trail = lambda live, m: (np.zeros(len(live), bool), np.full(len(live), 0.003))
    run = lambda fast: labels.trail_sim(w, np.array([0]), np.array([0]), np.array([-np.inf]), np.array([-0.03]),
                                        0.05, 0.002, np.inf, False, trail, 5, fast)
    res, end = run(0)                  # first decision at minute 5: the stop lands above the price -> the close
    assert end[0] == 5 and res[0] == pytest.approx(-0.004, abs=1e-6)
    res, end = run(30)                 # every minute: trailing from minute 1, the stop follows the peak
    assert end[0] == 4 and res[0] == pytest.approx(0.0225 - 0.003, abs=1e-6)


def test_history_gaps_are_filled_even_after_live_minutes(tmp_path):
    """Live minutes written first must not hide missing history (26.10: 93 of 102 coins had no past candles)."""
    import asyncio
    from backend.vivaly import engine as engine_mod
    store = BarStore(tmp_path)
    now = 1_790_000_000 // 86400 * 86400 + 3600
    start = now - 3 * 86400
    t, x = walk(4 * 1440, seed=5)
    t = t - t[0] + start // 86400 * 86400
    live = (t >= now - 600) & (t < now)
    store.write('XUSDT', t[live], x[live])           # only the last 10 minutes are known

    calls = []

    class Feed:
        async def backfill_klines_archive(self, sym, day):
            calls.append(('archive', day))
            m = t // 86400 == day
            store.write(sym, t[m], x[m])
            return True

        async def backfill(self, sym, a, b):
            calls.append(('rest', a, b))
            m = (t >= a) & (t < b)
            store.write(sym, t[m], x[m])

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.bars, e.feed = store, Feed()
    asyncio.run(e.fill_candle_gaps('XUSDT', start, now))
    _, got = store.load('XUSDT', start, now - 120)
    assert np.isfinite(got[:, C['close']]).all()
    assert sum(1 for c in calls if c[0] == 'archive') == 3     # three whole past days
    calls.clear()
    asyncio.run(e.fill_candle_gaps('XUSDT', start, now))
    assert not calls                                          # nothing missing: no requests


def test_long_history_dataset_chunked_and_sparse(tmp_path):
    """90/180-day training: features month by month give the same rows as one pass; old decisions are hourly."""
    from backend.vivaly import train
    store = BarStore(tmp_path)
    t, x = walk(10 * 1440, seed=7)
    for sym in ('BTCUSDT', 'ETHUSDT', 'XUSDT'):
        store.write(sym, t, x)
    s = Settings(history_days=2, label_horizon_min=60)
    start, end = int(t[0]) + 3 * 86400, int(t[0]) + 9 * 86400
    one = train.Dataset(store, ['XUSDT'], start, end, s)
    data = train.Dataset(store, ['XUSDT'], start, end, s)
    tt, raw = data.load('XUSDT')
    at = data.x_parts[0][1]
    names, m, lab, held, path, _ = data.chunked(tt, raw, at, s, chunk_days=2)
    full = one.matrix[:, :len(names)]
    close = np.isclose(m, full, rtol=1e-3, atol=1e-6, equal_nan=True)
    # only indicators longer than the warm-up (history_days, as in the live ring) may differ
    short = [j for j, n in enumerate(names) if n.startswith('m1_')]
    assert close[:, short].mean() > 0.99
    assert np.allclose(lab['LONG'], one.labels['LONG'], equal_nan=True)
    assert (held['LONG'] == one.held['LONG']).all()
    assert np.allclose(path['SHORT'], one.path['SHORT'], equal_nan=True)
    sparse = train.Dataset(store, ['XUSDT'], start, end, s, sparse_before=start + 3 * 86400)
    old = sparse.time < start + 3 * 86400
    assert old.any() and (sparse.time[old] % 3600 == 0).all()
    assert (sparse.time[~old] % 900 == 0).all() and (sparse.time[~old] % 3600 != 0).any()


def test_deep_history_grows_30_days_for_all_coins(tmp_path, monkeypatch):
    """Long history (owner 26.10: a year, 30 days at a time): the coin with the shortest history goes next, month
    files only, a coin stops at its listing."""
    import asyncio
    import calendar
    from backend.vivaly import engine as engine_mod
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    store = BarStore(tmp_path / 'bars')
    today = 1_790_000_000 // 86400
    listed = {'XUSDT': today - 1000, 'YUSDT': today - 130, 'ZUSDT': today - 1000}
    calls = []

    class Feed:
        def now(self):
            return today * 86400 + 3600

        async def backfill_klines_month(self, sym, y, m):
            calls.append((sym, y, m))
            a = calendar.timegm((y, m, 1, 0, 0, 0)) // 86400
            b = calendar.timegm((y + m // 12, m % 12 + 1, 1, 0, 0, 0)) // 86400
            a = max(a, listed[sym])
            if a >= b:
                return False
            t = np.arange(a * 86400, b * 86400, 60)
            x = np.full((len(t), len(COLS)), np.nan)
            x[:, C['close']] = 1.0
            store.write(sym, t, x)
            return True

        async def backfill_metrics(self, sym, day, strict=False):
            pass

        async def backfill_funding(self, sym, start, end=None):
            pass

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.bars, e.feed, e.settings = store, Feed(), Settings()
    e.universe, e.deep, e.deep_failed, e.errors = ['XUSDT', 'YUSDT'], {}, {}, {}
    e.members = {'XUSDT': {today}, 'YUSDT': {today}, 'ZUSDT': {today - 100, today - 99}}   # Z: in a list 100 days ago
    order, load = [], e.load_deep

    async def logged(sym, first, last):
        order.append((sym, last - first))
        return await load(sym, first, last)

    e.load_deep = logged
    while asyncio.run(e.deepen()):
        assert len(order) < 40
    done = e.deep_done()
    target = today - (365 + 21 + 3)
    assert done['XUSDT'] == target and done['YUSDT'] == target       # Y stopped at its listing
    assert done['ZUSDT'] == today - 100 - 21 - 3                      # a past-list coin: back to its list days only
    assert e.deep['state'] == 'READY'
    assert {o[0] for o in order[:2]} == {'XUSDT', 'YUSDT'}                # both grow before either goes further
    assert all(n <= 30 for _, n in order)
    xs = [c for c in calls if c[0] == 'XUSDT']
    assert len(set(xs)) == len(xs) and len(calls) - len(set(calls)) <= 1   # once (the listing month maybe twice)
    t, x = store.load('XUSDT', target * 86400, (today - 53) * 86400)
    assert np.isfinite(x[:, C['close']]).all()


def test_stop_fills_at_open_when_the_minute_gaps_through_it():
    """Audit 26.10 #9: a minute that opens beyond the stop fills at its open, not at the stop price."""
    o = np.array([100.0, 100.0, 97.0, 97.0])
    h, l, c = o + 0.1, o - 0.1, o
    m, price, reason = labels.simulate(h, l, c, np.array([0]), [100], [99], [101], [100.2], [1], 3, o)
    assert reason[0] == 1 and m[0] == 2 and price[0] == pytest.approx(97.0)
    _, price, _ = labels.simulate(h, l, c, np.array([0]), [100], [99], [101], [100.2], [1], 3)
    assert price[0] == pytest.approx(99.0)        # without opens: the old (optimistic) fill


def test_labels_dropped_where_minutes_are_missing():
    """Audit #14: flat filled candles are not a market, labels over long holes are NaN."""
    t, x = walk(3000)
    raw = x.copy()
    raw[500:560] = np.nan
    lab, held = labels.entry_labels(t, fill(raw), np.array([300, 1500]), STOP_GRID_PCT, Settings(), raw)
    assert np.isnan(lab['LONG'][0]).all() and (held['LONG'][0] == -1).all()
    assert np.isfinite(lab['LONG'][1]).all()


def test_funding_only_at_settlements():
    """Audit #8: the predicted rate stored every minute is not paid; settlements every 4 h are all paid."""
    t = 1_790_000_000 // 86400 * 86400 + 60 * np.arange(1440)
    live = np.full(1440, 0.001)                  # predicted rate every minute (live feed before 26.10)
    assert labels.settlements(t, live).sum() == 0
    four = np.full(1440, np.nan)
    four[::240] = 0.001                           # coin with 4 h funding
    assert labels.funding_paid(t, four, np.array([0]), np.array([1439]), 1.0)[0] == pytest.approx(0.005)
    tt, x = walk(1440)
    x[:, C['funding_rate']] = live
    names, m = features.compute(tt, x, [1439])
    assert np.isnan(m[0, names.index('funding_rate')])           # history and live: only the paid rate
    x[:, C['funding_rate']] = np.nan
    x[600, C['funding_rate']] = 0.0003
    names, m = features.compute(tt, x, [1000])
    assert m[0, names.index('funding_rate')] == pytest.approx(3.0)


def test_backfill_funding_removes_the_old_predicted_rate(tmp_path):
    """Audit 2 #3: minutes of the predicted rate (live feed before 26.10) hid the settlements next to them; the backfill
    writes the paid rates and clears the rest, so 00:00 and 08:00 are settlements again."""
    import asyncio
    from backend.vivaly import feed as feed_mod
    day = 1_790_000_000 // 86400
    t = day * 86400 + 60 * np.arange(1440)
    store = BarStore(tmp_path)
    x = np.full((1440, len(COLS)), np.nan)
    x[:, C['funding_rate']] = 0.0007                       # predicted rate every minute
    store.write('XUSDT', t, x)
    paid = [day * 86400, day * 86400 + 28800, day * 86400 + 57600]

    class F(feed_mod.Feed):
        def __init__(self):
            self.store = store

        def now(self):
            return day * 86400 + 86400 + 3600

        async def get(self, path, weight=1, **params):
            return [dict(fundingTime=v * 1000, fundingRate='0.0001') for v in paid]

    asyncio.run(F().backfill_funding('XUSDT', day * 86400))
    tt, raw = store.load('XUSDT', day * 86400, day * 86400 + 86400)
    rate = raw[:, C['funding_rate']]
    assert np.isfinite(rate).sum() == 3
    assert labels.settlements(tt, rate).sum() == 3
    assert labels.funding_paid(tt, rate, np.array([0]), np.array([1439]), 1.0)[0] == pytest.approx(0.0002)


def test_exit_target_uses_the_recipe_time_cost():
    """Audit 2 #4: the exit AI weighs time like the chosen entry recipe (lam), not the default."""
    t, x = walk(3000)
    s = Settings()
    trades = (np.array([100, 400]), np.array([1.0, -1.0]), np.array([2.0, 2.0]))
    p0, _, _, y0 = labels.exit_rows(t, x, trades, s, checkpoints=3, rng=np.random.default_rng(1), lam=0.0)
    p1, _, _, y1 = labels.exit_rows(t, x, trades, s, checkpoints=3, rng=np.random.default_rng(1), lam=0.15)
    assert len(p0) and (p0 == p1).all()
    assert (y1 <= y0 + 1e-9).all() and (y1 < y0).any()


def test_side_check_flags_one_sided_tests():
    from backend.vivaly import train
    assert train.side_check(dict(trades=428, long=406, short=22), 'd14_t15')['warning'] == 'LONG 95 %'
    assert 'warning' not in train.side_check(dict(trades=100, long=53, short=47), 'd7')
    assert train.side_check(None, 'd7') is None


def test_coin_lists_by_volatility_every_day():
    """Owner 26.10: coins by volatility among liquid ones, the same rule for every past day, from whole days before."""
    from backend.vivaly import universe
    d0 = 20000
    days = np.arange(d0, d0 + 40)

    def st(rng, turn):
        return days, np.asarray(rng, float), np.asarray(turn, float)

    calm, wild = np.full(40, 0.02), np.full(40, 0.02)
    wild[20:] = 0.15                                          # B gets volatile from day 20
    stats = {'AUSDT': st(np.full(40, 0.05), np.full(40, 50e6)), 'BUSDT': st(wild, np.full(40, 50e6)),
             'CUSDT': st(np.full(40, 0.30), np.full(40, 1e6)),     # wild but illiquid: never
             'DUSDT': st(calm, np.full(40, 50e6)), 'BTCUSDT': st(calm, np.full(40, 1e9)),
             'ETHUSDT': st(calm, np.full(40, 1e9))}
    out = universe.lists(stats, {'DUSDT': d0 + 30}, [d0 + 15, d0 + 21, d0 + 36], 1, 10e6)
    assert out[d0 + 15][0] == 'AUSDT'
    assert out[d0 + 21][0] == 'AUSDT'                         # day 20 alone is not enough: mean over 14 days
    assert out[d0 + 36][0] == 'BUSDT'
    assert all('CUSDT' not in v for v in out.values())
    assert all({'BTCUSDT', 'ETHUSDT'} <= set(v) for v in out.values())
    m = universe.members(out, d0 + 20, d0 + 40)
    assert m['AUSDT'] == {d0 + 21} and m['BUSDT'] == {d0 + 36}


def test_training_uses_a_coin_only_on_its_list_days(tmp_path):
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path / 'b', coins=3, days=8)
    s = Settings()
    first = end // 86400 - 8
    members = {sym: {first + 6} for sym in syms}
    members['BTCUSDT'] = members['ETHUSDT'] = set(range(first, first + 9))
    data = train.Dataset(store, syms, end - 4 * 86400, end - 6 * 3600, s, members=members)
    assert len(data.time) and set((data.time // 86400).astype(int)) == {first + 6}


def test_refresh_universe_writes_lists_for_every_past_day(tmp_path, monkeypatch):
    import asyncio
    from backend.vivaly import engine as engine_mod, universe
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    monkeypatch.setattr(universe, 'PATH', tmp_path / 'universe_history.json')
    today = 1_790_000_000 // 86400
    vol = {'AUSDT': 0.08, 'BUSDT': 0.03, 'BTCUSDT': 0.02, 'ETHUSDT': 0.02}

    class Feed:
        def now(self):
            return today * 86400 + 600

        async def candidates(self):
            return {s: today - 900 for s in vol}

        async def daily_klines(self, sym, days):
            return [[d * 86400000, 1, 1 + vol[sym], 1, 1, 0, 0, 1e6 if sym == 'BUSDT' else 50e6]
                    for d in range(today - days, today)]

        async def subscribe(self, syms):
            self.subscribed = syms

    class Paper:
        def open_symbols(self):
            return set()

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.feed, e.settings, e.paper = Feed(), Settings(), Paper()
    e.real = type('R', (), {'state': {'positions': {}}})()
    e.universe, e.rings, e.ready, e.members = [], {}, set(), {}
    asyncio.run(e.refresh_universe())
    h = universe.load()
    assert e.universe == ['AUSDT', 'BTCUSDT', 'ETHUSDT']
    assert len(h) == 365 + 21 + 3 + 1 and e.members['AUSDT'] == set(h)


def synthetic_store(tmp_path, coins=12, days=8, drift=-0.0002):
    """Coins that all fall together plus their own noise: a market where "short everything" looks good."""
    store = BarStore(tmp_path)
    n = days * 1440
    rng = np.random.default_rng(11)
    market = np.cumsum(rng.normal(drift, 0.0008, n))
    syms = [f'C{i}USDT' for i in range(coins)]
    for k, sym in enumerate(['BTCUSDT', 'ETHUSDT'] + syms):
        t, x = walk(n, seed=20 + k)
        own = np.log(x[:, C['close']] / 100)
        c = 100 * np.exp(market + own)
        o = np.r_[c[0], c[:-1]]
        x[:, C['open']], x[:, C['close']] = o, c
        x[:, C['high']], x[:, C['low']] = np.maximum(o, c) * 1.0004, np.minimum(o, c) * 0.9996
        x[:, C['funding_rate']] = np.where(t % 28800 == 0, 0.0001, np.nan)
        store.write(sym, t, x)
    return store, syms, int(t[-1]) + 60


def test_dataset_built_in_processes_equals_one_process(tmp_path, monkeypatch):
    """Owner 27.10 (speed): the coins of a Dataset are built in several processes (coin_map); the rows, their order
    and the labels are the same as in one process."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path, coins=4, days=5)
    s = Settings(history_days=2, label_horizon_min=120)
    monkeypatch.setattr(train, 'PARALLEL_MIN_COINS', 2)
    monkeypatch.setattr(train, 'threads', lambda: 3)
    many = train.Dataset(store, syms, end - 2 * 86400, end - 3 * 3600, s, targets=train.TARGETS)
    monkeypatch.setattr(train, 'threads', lambda: 1)
    one = train.Dataset(store, syms, end - 2 * 86400, end - 3 * 3600, s, targets=train.TARGETS)
    assert len(one.time) > 0 and list(many.symbol) == list(one.symbol)
    np.testing.assert_array_equal(many.time, one.time)
    np.testing.assert_array_equal(many.matrix, one.matrix)
    np.testing.assert_array_equal(many.labels['SHORT'], one.labels['SHORT'])
    np.testing.assert_array_equal(many.tlabels['goal']['LONG'], one.tlabels['goal']['LONG'])
    assert [p[0] for p in many.x_parts] == [p[0] for p in one.x_parts]


def test_relative_target_removes_the_market_move(tmp_path):
    """Audit #2: the target is the coin against the average coin at that moment, so a falling market does not teach
    "short is good everywhere"."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path, days=5)
    s = Settings(history_days=2, label_horizon_min=120)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 3 * 3600, s)
    idx = np.arange(len(data.time))
    lv = np.full(len(idx), 4)
    short_abs = np.nanmean(data.labels['SHORT'][idx, 4])
    # the typical (median) coin is worth only the costs on both sides
    short_rel = np.nanmedian(data.target('SHORT', idx, lv, 0.0))
    long_rel = np.nanmedian(data.target('LONG', idx, lv, 0.0))
    cost = 100 * s.round_trip_cost()
    assert short_abs > long_rel + 0.1                           # the raw label favours shorts
    assert short_rel == pytest.approx(-cost, abs=0.02) and long_rel == pytest.approx(-cost, abs=0.02)
    # time cost: the longer a trade is held, the lower its value
    slow = np.nanmedian(data.target('SHORT', idx, lv, 1.0))
    assert abs(slow - short_rel) < 1.0                          # relative: the average coin pays it too
    g = train.group_mean(np.array([1, 1, 2, 2, 2]), np.array([[1.0], [3.0], [np.nan], [5.0], [7.0]]), min_count=2)
    assert g[:, 0] == pytest.approx([2, 2, 6, 6, 6])
    # median: one pumping coin does not make every other long look bad
    m = train.group_median(np.zeros(11), np.r_[np.zeros(10), 30.0][:, None], min_count=10)
    assert (m == 0).all()


def test_portfolio_one_trade_per_coin_and_ten_slots():
    """Audit #1: in the test a coin is held once at a time and at most 10 positions are open."""
    from backend.vivaly import train
    times = np.repeat(np.arange(4) * 900, 15).astype(float)
    syms = np.tile(np.array([f'S{i}' for i in range(15)]), 4)
    value = np.tile(np.arange(15, 0, -1), 4).astype(float)
    res = np.ones(60)
    held = np.full(60, 120.0)                      # 2 h: still open at the next decisions
    out = train.portfolio(times, syms, value, np.ones(60, bool), res, held)
    assert out['trades'] == 10 and out['total'] == 10
    held[:] = 10                                   # 10 min: free again 15 min later
    assert train.portfolio(times, syms, value, np.ones(60, bool), res, held)['trades'] == 40


def test_portfolio_carry_keeps_slots_between_ledger_pieces():
    """26.10 "1300 % в сутки": every hourly forward piece started with an empty portfolio and refilled all 10 slots.
    With carry the positions of the previous piece still hold their slots and coins."""
    import json
    from backend.vivaly import train
    times = np.repeat(np.arange(4) * 900, 15).astype(float)
    syms = np.tile(np.array([f'S{i}' for i in range(15)]), 4)
    value = np.tile(np.arange(15, 0, -1), 4).astype(float)
    res, held, take = np.ones(60), np.full(60, 120.0), np.ones(60, bool)
    whole = train.portfolio(times, syms, value, take, res, held)['trades']
    carry, pieces = {}, 0
    for k in range(4):                              # the same hours scored in 4 pieces, state through JSON like ledger
        m = times == k * 900
        pieces += train.portfolio(times[m], syms[m], value[m], take[m], res[m], held[m], carry=carry)['trades']
        carry = json.loads(json.dumps(carry))
    assert pieces == whole == 10
    empty = sum(train.portfolio(times[times == k * 900], syms[:15], value[:15], take[:15], res[:15], held[:15])['trades']
                for k in range(4))
    assert empty == 40                              # the old way: 4x the trades


def test_ledger_trades_mean():
    from backend.vivaly import train
    book = dict(entries=[dict(lo=0, hi=3600, total=3.0, trades=10), dict(lo=3600, hi=7200, total=-1.0, trades=10)])
    assert train.ledger_trades(book) == (20, 0.1)
    assert train.ledger_trades(None) == (0, None)


def test_gate_blocks_choices_that_lose_in_plain_money():
    """Owner 26.10: "better than the typical coin" is not enough, the plain net estimate must be >= min_net_pct."""
    from backend.vivaly import train
    s = Settings(min_edge_pct=0.1, min_net_pct=0.0)
    pred = np.full((2, 16), -1.0)
    pred[:, 3] = 0.5            # LONG level 3 best relative choice
    pred[:, 8 + 5] = 0.3        # SHORT level 5 second
    gate = np.full((2, 16), -0.2)
    gate[1, 8 + 5] = 0.1        # row 1: only the short makes money in plain terms
    side, level, value, take = train.choose(pred, s, gate=gate)
    assert not take[0]
    assert take[1] and side[1] == -1 and level[1] == 5
    side, level, value, take = train.choose(pred, s)
    assert take.all() and (side == 1).all()


def test_level_bias_shrinks_optimistic_levels(tmp_path):
    """Option A (owner 26.10): per side x level, how much the chosen estimates exceeded the real target on the test,
    shrunk by BIAS_PRIOR trades and never negative."""
    from backend.vivaly import train

    class Const:
        def __init__(self, v):
            self.v = v

    store, syms, end = synthetic_store(tmp_path, days=4)
    s = Settings(history_days=2, label_horizon_min=120, min_edge_pct=0.0, stop_floor_atr15=0)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 3 * 3600, s)
    mask = np.isfinite(data.labels['LONG'][:, 3])
    fake = np.full((mask.sum(), 16), -9.0)
    fake[:, 3] = 5.0                                            # always LONG level 3, very optimistic
    orig = train.entry_predict
    train.entry_predict = lambda *a, **k: fake
    try:
        bias = train.level_bias(object(), [], data, mask, s, 0.0, prior=0)
        shrunk = train.level_bias(object(), [], data, mask, s, 0.0, prior=10 ** 9)
    finally:
        train.entry_predict = orig
    real = np.nanmean(data.target('LONG', np.flatnonzero(mask), np.full(mask.sum(), 3), 0.0))
    assert bias[3] == pytest.approx(5.0 - real, abs=1e-3)
    assert all(b == 0 for j, b in enumerate(bias) if j != 3)
    assert shrunk[3] < 1e-3


def test_entry_test_can_close_by_the_exit_ai(tmp_path):
    """evaluate_entry(exit_ai=...): the trades taken are closed like the bot (first check where the exit AI says
    close); an exit AI that never closes leaves the stop / break-even result."""
    from backend.vivaly import train
    Fixed = _Const              # module level: the replay runs in coin_map processes (pickled)

    store, syms, end = synthetic_store(tmp_path, days=4)
    s = Settings(history_days=2, label_horizon_min=120, min_edge_pct=0.0, stop_floor_atr15=0)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 3 * 3600, s)
    mask = np.isfinite(data.labels['LONG'][:, 3])
    fake = np.full((mask.sum(), 16), -9.0)
    fake[:, 3] = 5.0                                            # always LONG level 3
    names = list(train.STATE)                                   # the exit AI may use any computed columns
    orig = train.entry_predict
    train.entry_predict = lambda *a, **k: fake
    try:
        rule = train.evaluate_entry(object(), [], data, mask, s, 0.0)
        hold = train.evaluate_entry(object(), [], data, mask, s, 0.0, exit_ai=(Fixed(5.0), names, 0.3))
        cut = train.evaluate_entry(object(), [], data, mask, s.model_copy(update=dict(pause_after_close_s=0)), 0.0,
                                   exit_ai=(Fixed(-5.0), names, 0.3))
        paused = train.evaluate_entry(object(), [], data, mask, s, 0.0, exit_ai=(Fixed(-5.0), names, 0.3))
    finally:
        train.entry_predict = orig
    assert rule['exit'] == 'rule' and hold['exit'] == 'AI'
    assert hold['total'] == pytest.approx(rule['total']) and hold['trades'] == rule['trades']
    # closing at the first check (5 minutes) frees slots: more trades, each held 5 minutes
    assert cut['trades'] > rule['trades'] and cut['hours'] <= 5 / 60 + 1e-6 and cut['replayed'] == 1.0
    # owner 27.10: after a close the coin waits 15 minutes, so fewer re-entries
    assert 0 < paused['trades'] < cut['trades'] and paused['hours'] < rule['hours']


def test_recipe_switch_needs_a_clear_margin():
    from backend.vivaly import train
    assert train.pick({'d7': 5.0, 'd14': 5.5}, 'd7', 1.0) == 'd7'
    assert train.pick({'d7': 5.0, 'd14': 6.5}, 'd7', 1.0) == 'd14'
    assert train.pick({'d7': 5.0, 'd14': 4.0}, None, 1.0) == 'd7'
    assert train.pick({}, 'd7', 1.0) is None
    # owner 26.10: mean per trade, switch when better by 0.1 %
    assert train.pick({'d7': 0.10, 'd14': 0.15}, 'd7', 0.1) == 'd7'
    assert train.pick({'d7': 0.10, 'd14': 0.25}, 'd7', 0.1) == 'd14'


def test_hourly_training_end_to_end(tmp_path, monkeypatch):
    """Two hourly runs on a small synthetic market: recipes, 48 h style test, working models up to now - horizon,
    forward test of last hour's models, exit AI with a threshold chosen on other trades, no *_known features."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path / 'bars', days=8)
    home = tmp_path / 'home'
    for name, value in dict(HOME=home, MODELS=home / 'models', RECIPE_MODELS=home / 'models' / 'recipes',
                            REPORT=home / 'training.json', HISTORY=home / 'h.jsonl', LEDGER=home / 'ledger.json',
                            LONG=home / 'models' / 'long', LONG_REPORT=home / 'long.json',
                            PROGRESS=home / 'train_progress.json').items():
        monkeypatch.setattr(train, name, value)
    monkeypatch.setattr(train, 'VARIANTS', (('d3', 3, None), ('d4_t0', 4, 0.0), ('d3_g', 3, None),
                                            ('goal_d3', 3, 0.0), ('fast_d3', 3, 0.0)))
    monkeypatch.setattr(train, 'GATED', {'d3_g': 'd3'})
    monkeypatch.setattr(train, 'LONG_VARIANTS', (('d5', 5, None), ('goal_d5', 5, 0.0)))
    monkeypatch.setattr(train, 'EXIT_MIN_ROWS', 50)
    s = Settings(history_days=2, label_horizon_min=120, test_hours=12, exit_trade_min=180, exit_horizon_min=60,
                 min_edge_pct=-5.0, ledger_min_hours=1, goal_horizon_min=240, fast_horizon_min=15,
                 long_training=True)
    first = train.run(s, store, now=end - 3600, universe=syms)
    assert 'error' not in first, first
    # owner 28.10: the panel's progress bar — both phases, the exit phase ended on its last step
    prog = train.read_progress()
    assert prog['kind'] == 'hourly' and set(prog['phases']) == {'entry', 'exit'} and prog['phases']['entry']['done']
    assert prog['phase'] == 'exit' and prog['step'] == prog['steps'] - 1 and prog['expected'] == {}
    assert set(first['scores']) == {'d3', 'd4_t0', 'd3_g', 'goal_d3', 'fast_d3'} and first['basis'] in ('test', 'test_sum')
    # owner 27.10: all targets on one common test window, the one of the longest trade (goal labels need 4 h)
    assert first['scores']['goal_d3']['target'] == 'goal' and first['scores']['fast_d3']['target'] == 'fast'
    assert first['scores']['goal_d3']['test'][1] == end - 3600 - 240 * 60
    assert first['scores']['d3']['test'] == first['scores']['goal_d3']['test'] == first['scores']['fast_d3']['test']
    # the fast recipe trades a model up to now - 15 min; the forward test scores the one up to now - 2 h
    assert train.working('fast_d3')[1]['fit_end'] == end - 3600 - 15 * 60
    assert train.working('fast_d3', scored=True)[1]['fit_end'] == end - 3600 - 120 * 60
    # owner 28.10: goals 1 and 2 trade a model up to now - 1 h (their label), scored like fast
    assert train.working('d3')[1]['fit_end'] == end - 3600 - 60 * 60
    assert train.working('d3', scored=True)[1]['fit_end'] == end - 3600 - 120 * 60
    assert 'take_pct' not in train.working('fast_d3')[1] and train.working('goal_d3')[1]['target'] == 'goal'
    champ = json.loads((home / 'models' / 'champion.json').read_text())
    assert champ['version'] == 'v1.0' and champ['target'] == train.target_of(first['recipe'])
    assert first['variants']['d3_g']['gated'] and len(first['variants']['d3']['level_bias']) == 16
    assert min(first['variants']['d3']['level_bias']) >= 0
    work = train.working('d3_g')
    assert work is not None and train.gate_of('d3_g', work[1]) is not None    # gate saved with the working model
    assert train.gate_of('d3', train.working('d3')[1]) is None
    assert first['scores']['d3']['slots1']['trades'] <= first['scores']['d3']['trades']
    assert set(first['scores']['d3']['floors']) == {str(k) for k in train.STOP_FLOOR_CHECK}
    assert first['scores']['d3']['floors']['0.0']['trades'] >= 1
    assert first['side_check']['recipe'] == first['recipe'] and 0 <= first['side_check']['long_share'] <= 1
    assert first['scores']['d3']['trades'] <= len(syms) * 12 * 4
    meta = json.loads((home / 'models' / 'champion.json').read_text())
    entry, exit_, m = train.load(meta['id'])
    ex = first['exit_scores']
    if m['exit_goal'] == train.RULE_GOAL:      # the rule (no exit AI) can win the mean check too (audit P4)
        assert exit_ is None and m['exit_mode'] == 'RULE' and ex['loss'] is None
    elif m['exit_goal'] in train.TRAIL_NAMES:   # a trailing goal won: its distance menu goes to the bot
        assert exit_ is not None and m['exit_trail']['goal'] == m['exit_goal'] and m['exit_names'][-1] == 'trail_distance'
        assert m['exit_objective'] == 'l2' and ex['target'] == 'trailing'
    else:
        assert exit_ is not None and m['exit_mode'] == 'AI' and m['exit_goal'] in dict(train.EXIT_GOALS)
        assert m['exit_objective'] in train.EXIT_OBJECTIVES and ex['loss'] in train.EXIT_OBJECTIVES
        assert m['exit_trail'] is None
    assert first['exit_rows']['rows'] > 0 and first['exit_rows']['test_picks'] in ('bot', 'top')
    live = {g for g, r in ex['objectives'].items() if r.get('live', True)}
    assert live == set(dict(train.EXIT_GOALS)) | train.TRAIL_NAMES and ex['objective'] in live | {train.RULE_GOAL}, ex
    assert 'trail_error' not in first, first.get('trail_error')
    assert {g[0] for g in train.TRAIL_GOALS} <= set(ex['objectives'])
    assert ex['objective'] == ex['pick']['goal'] and train.RULE_GOAL in ex['pick']['mean']
    assert set(ex['objectives']) | {train.RULE_GOAL} <= set(ex['goal_titles'])   # removed goals keep titles (old trades)
    # the bot's model learned up to now - its label (owner 28.10: 1 h, fast 15 min); the forward test scores the one
    # that learned up to where the scored trades are complete
    assert m['fit_end'] == end - 3600 - {'rel': 60, 'goal': 60, 'fast': 15}[train.target_of(first['recipe'])] * 60
    assert train.working(first['recipe'], scored=True)[1]['fit_end'] == end - 3600 - {
        'rel': 120, 'goal': 240, 'fast': 120}[train.target_of(first['recipe'])] * 60
    hp = first['scores']['d3']['hour_path']
    assert hp is None or (hp['peak'] >= 0 >= hp['drawdown'] and 1 <= hp['minutes'] <= 60), hp
    assert not any(n.endswith('_known') for n in m['names'] + (m['exit_names'] or []))
    assert not any(n.startswith('book_') or n.startswith('liq_') for n in m['names'])   # never recorded here
    long = train.run_long(s, store, now=end - 3600, universe=syms)
    assert long['variants']['d5'].get('rows'), long
    # the goal target learns from the long history too, up to where its 4 h labels are complete
    assert long['variants']['goal_d5'].get('rows'), long
    assert train.working('goal_d5')[1]['target'] == 'goal'
    assert train.working('goal_d5')[1]['fit_end'] == end - 3600 - 240 * 60
    second = train.run(s, store, now=end, universe=syms)
    assert 'error' not in second, second
    # the 48 h test is closed by the exit goal trained again only on trades that end before it
    el = second['test_exit']
    if exit_ is not None:
        assert 'error' not in el and el['exit'] == m['exit_goal'], el
    else:
        assert el['exit'] == train.RULE_GOAL
    if exit_ is not None:      # forward hours of the recipe in work also scored without exit AI (audit P7)
        fw = second['exit_forward']
        assert fw is None or set(fw) == {'ai', 'rule', 'hours'}
    ledger = json.loads((home / 'ledger.json').read_text())
    assert ledger['d3']['entries'] and ledger['d3']['entries'][-1]['hi'] == end - 120 * 60
    assert ledger['goal_d3']['until'] == end - 240 * 60             # scored only where its 4 h labels are complete
    assert ledger['fast_d3']['until'] == end - 120 * 60 and ledger['fast_d3']['entries']
    champ2 = json.loads((home / 'models' / 'champion.json').read_text())
    assert champ2['version'] == ('v1.1' if second['recipe'] == first['recipe'] else 'v2.0')
    assert ledger['d5']['entries']                                    # long model: forward test after its training
    assert ledger['goal_d5']['until'] == end - 240 * 60
    assert second['forward']['d3']['hours'] == pytest.approx(1.0)


def test_forward_summary_windows_and_alert(tmp_path, monkeypatch):
    """forward.summary(): the kept hours of the working recipe split into 24 h / 72 h, warning only on real losses."""
    from backend.vivaly import forward

    def book(entries):
        return dict(entries=entries)

    def entry(hi, total, trades, long=1, short=0):
        return dict(lo=hi - 3600, hi=hi, total=total, trades=trades, value=total, long=long, short=short,
                    long_total=total, short_total=0.0)

    now = 1_793_000_000
    # 40 hours, 3 trades an hour: the last 24 h lose, the older ones win
    old = [entry(now - h * 3600, +0.6, 3) for h in range(39, 23, -1)]
    new = [entry(now - h * 3600, -0.6, 3) for h in range(23, -1, -1)]
    f = forward.summary(book(old + new), recipe='d14')
    assert f['recipe'] == 'd14' and f['until'] == now
    w24, w72 = f['windows'][24], f['windows'][72]
    assert w24['trades'] == 72 and w24['mean'] == pytest.approx(-0.2) and w24['state'] == 'bad' and f['alert']
    assert w72['trades'] == 120 and w72['hours'] == pytest.approx(40.0) and w72['state'] == 'ok'
    # too little: no verdict, no alert
    short = forward.summary(book([entry(now, -5.0, 2)]), recipe='d7')
    assert short['windows'][24]['state'] == 'collecting' and not short['alert']
    # nothing at all
    assert forward.summary(None, recipe='d7')['windows'] == {} and not forward.summary(None, recipe='d7')['alert']


def test_forward_reads_the_ledger_once(tmp_path, monkeypatch):
    from backend.vivaly import forward, train
    path = tmp_path / 'ledger.json'
    path.write_text(json.dumps({'d7': {'entries': [{'lo': 0, 'hi': 3600, 'total': 1.0, 'trades': 2}]}}))
    monkeypatch.setattr(train, 'LEDGER', path)
    monkeypatch.setattr(forward, '_cache', dict(key=None, ledger={}))
    assert forward.ledger()['d7']['entries']
    path.unlink()
    assert forward.ledger()['d7']['entries']        # kept from the cache while the file does not change


def test_stop_floor_blocks_stops_inside_the_coins_noise():
    """Owner 26.10 ("Fix stop placement for scalping"): no stop narrower than stop_floor_atr15 x 15-minute ATR.
    Paper: 1.3 % stops on coins moving ~1.2 % in 15 min were mostly hit within minutes."""
    from backend.vivaly import train
    names = ['x', 'm15_atr_14']
    matrix = np.array([[0, 0.002], [0, 0.0065], [0, np.nan], [0, 0.05]])
    ok = train.stop_floor(names, matrix, 2.0)
    assert ok[0].tolist() == [p >= 0.4 for p in STOP_GRID_PCT]          # calm coin: every level from 0.4 %
    assert ok[1].tolist() == [p >= 1.3 for p in STOP_GRID_PCT]          # 0.65 % ATR15: from 1.3 %
    assert ok[2].all() and not ok[3].any()                              # unknown ATR: no floor; 5 % ATR15: nothing
    assert train.stop_floor(names, matrix, 0).all() and train.stop_floor(['x'], matrix[:, :1], 2.0).all()
    s = Settings(min_edge_pct=0.0)
    pred = np.full((2, 16), -1.0)
    pred[:, 3] = 0.5                                                    # LONG 1.3 % best
    pred[:, 8 + 6] = 0.2                                                # SHORT 4.5 % second
    side, level, value, take = train.choose(pred, s, ok[[0, 3]])
    assert side[0] == 1 and level[0] == 3 and take[0]
    assert not take[1]                                                  # every level blocked: no entry
    tight = train.stop_floor(names, np.array([[0, 0.009]]), 2.0)        # 0.9 % ATR15: from 2.0 %
    side, level, value, take = train.choose(pred[:1], s, tight & np.ones(len(STOP_GRID_PCT), bool))
    assert side[0] == -1 and STOP_GRID_PCT[level[0]] == 4.5 and value[0] == pytest.approx(0.2)


def test_exit_state_from_fair_entry_not_slippage(paper):
    """Exit AI sees the trade like in training (mid prices); paper money still pays the slippage reserve."""
    import backend.vivaly.engine as engine_mod
    p = paper.open('A', 'XUSDT', 'LONG', 99.99, 100.01, 1.0, 1000, {})
    assert p['entry'] > 100.01 and p['fair_entry'] == pytest.approx(100.0)

    class Feed:
        def now(self):
            return 1000 + 600

    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.feed = Feed()
    state = e.position_state(p, 100.0)
    assert state[0] == pytest.approx(0.0) and state[1] == pytest.approx(0.0)   # flat market = flat trade for the AI
    assert state[2] == pytest.approx(600 / 3600)


def test_deep_archive_error_is_retried_not_taken_as_listing(tmp_path, monkeypatch):
    """26.10: a 5xx/403 from the archive (or a dropped connection) must not mark a coin as having no older history;
    404 does (the month is before the listing). Several coins load at once."""
    import asyncio
    import httpx
    from backend.vivaly import engine as engine_mod, feed as feed_mod
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    today = 1_790_000_000 // 86400
    codes = {'XUSDT': 503, 'YUSDT': 404}
    seen = []

    class Client:
        def __init__(self, *a, **k): pass
        async def get(self, url):
            sym = url.split('/')[-3]
            seen.append(sym)
            return httpx.Response(codes[sym], request=httpx.Request('GET', url))

    monkeypatch.setattr(feed_mod.httpx, 'AsyncClient', Client)
    f = feed_mod.Feed.__new__(feed_mod.Feed)
    f.store = BarStore(tmp_path / 'bars')
    f.now = lambda: today * 86400 + 3600
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.bars, e.feed, e.settings = f.store, f, Settings()
    e.universe, e.deep, e.deep_failed, e.errors = ['XUSDT', 'YUSDT'], {}, {}, {}
    e.members = {'XUSDT': {today}, 'YUSDT': {today}}
    assert asyncio.run(e.deepen())
    done = e.deep_done()
    assert 'XUSDT' not in done and 'HTTPStatusError' in e.errors['deep XUSDT'] and 'XUSDT' in e.deep_failed
    assert done['YUSDT'] == today - (365 + 21 + 3)          # 404: not listed yet, stop going back
    assert {'XUSDT', 'YUSDT'} <= set(seen) and e.deep['pct'] < 100

def test_fast_labels_take_stop_and_time_limit():
    """Fast target: +take net when the take price trades before the stop, the stop when it comes first (or in the
    same minute), else the close after the time limit minus costs."""
    s = Settings(fast_take_pct=1.0, fast_horizon_min=5)
    cost = 100 * s.round_trip_cost()
    n = 40
    t = 1_790_000_000 // 86400 * 86400 + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    c = np.full(n, 100.0)
    c[11:] = 101.5                       # after the decision at minute 10: up 1.5 % in the next minute
    c[31:] = 98.0                        # after the decision at minute 30: down 2 %
    o = np.r_[c[0], c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']], x[:, C['low']] = np.maximum(o, c), np.minimum(o, c)
    x[:, C['spread_bps']] = 0.0
    lab, held = labels.fast_labels(t, x, np.array([10, 30, 20]), STOP_GRID_PCT, s)
    j = STOP_GRID_PCT.index(1.3)
    assert lab['LONG'][0, j] == pytest.approx(1.0) and held['LONG'][0, j] == 1          # take
    assert lab['SHORT'][0, j] == pytest.approx(-1.3 - cost)                             # stop
    assert lab['LONG'][1, j] == pytest.approx(-1.3 - cost) and held['LONG'][1, j] == 1
    assert lab['LONG'][2, j] == pytest.approx(-cost) and held['LONG'][2, j] == 5        # flat: time limit


def test_target_names():
    from backend.vivaly import train
    assert [train.trade_of(t) for t in train.TARGETS] == ['rel', 'goal', 'rel', 'rel']
    assert [train.target_of(k) for k in ('d14', 'd14_t0', 'd14_g', 'goal_d14', 'fast_d30', 'd90', 'grid_d90')] == \
        ['rel', 'rel', 'rel', 'goal', 'fast', 'rel', 'grid']
    assert train.learn_min('grid', Settings()) == 60 and train.TARGET_TITLE['grid'].startswith('цель 4')


def test_training_trimmed_for_speed():
    """Owner 28.10 (speed): the long run is off by default and the four weakest exit goals are gone."""
    from backend.vivaly import train
    assert Settings().long_training is False
    goals = set(dict(train.EXIT_GOALS)) | train.TRAIL_NAMES
    assert not goals & {'h60', 'trail_run_profit', 'trail_run_entry', 'trail_run_profit_pct'}
    assert goals == {'whole', 'h15', 'trail_keep_profit', 'trail_keep_entry', 'trail_keep_profit_pct',
                     'trail_keep_entry_pct', 'trail_run_entry_pct'}


def test_grid_labels_takes_moving_stop_and_hour():
    """Goal 4 (owner 28.10): 50 equal parts with takes at +1 ... +50 % net; after each take the stop moves one step
    behind it (first take -> break-even); the rest closes at the stop, or at market after the hour."""
    s = Settings(entry_label_min=10, grid_parts=50, grid_step_pct=1.0)
    cost = s.round_trip_cost()
    n = 80
    t = 1_790_000_000 // 86400 * 86400 + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    c = np.full(n, 100.0)
    up = lambda pct: 100 * (1 + pct / 100 + cost)            # price of +pct % net for a LONG from 100
    c[1:4] = [up(1.2), up(2.2), up(3.2)]                     # decision 0: takes 1, 2, 3 in minutes 1-3 ...
    c[4:11] = up(1.9)                                        # ... then back below +2 % -> the stop at +2 % (3rd take - 1)
    c[21:31] = 97.0                                          # decision 20: straight down -3 %
    c[41:51] = up(0.5)                                       # decision 40: no take, closes after the hour at +0.5 %
    o = np.r_[c[0], c[:-1]]
    x[:, C['open']], x[:, C['close']] = o, c
    x[:, C['high']], x[:, C['low']] = np.maximum(o, c), np.minimum(o, c)
    x[:, C['spread_bps']] = 0.0
    lab, held = labels.grid_labels(t, x, np.array([0, 20, 40, 75]), STOP_GRID_PCT, s)
    j = STOP_GRID_PCT.index(2.0)
    assert lab['LONG'][0, j] == pytest.approx((1 + 2 + 3 + 47 * 2) / 50) and held['LONG'][0, j] == 4
    assert lab['LONG'][1, j] == pytest.approx(-2.0 - 100 * cost) and held['LONG'][1, j] == 1
    assert lab['LONG'][2, j] == pytest.approx(0.5, abs=1e-9) and held['LONG'][2, j] == 10
    assert np.isnan(lab['LONG'][3]).all() and (held['LONG'][3] == -1).all()     # path past the data
    # short of the -3 % drop: takes 1 and 2 (3 % - costs), the rest closed at market after the hour
    assert lab['SHORT'][1, j] == pytest.approx((1 + 2 + 48 * (3 - 100 * cost)) / 50)
    big = Settings(entry_label_min=10, grid_parts=3, grid_step_pct=1.0)
    lab3, held3 = labels.grid_labels(t, x, np.array([0]), STOP_GRID_PCT, big)
    assert lab3['LONG'][0, j] == pytest.approx(2.0) and held3['LONG'][0, j] == 3          # every part taken


def test_trades_remember_the_exit_goal_that_managed_them(paper):
    """Owner 27.10: open and closed trades (paper and real) say which exit goal manages / closed them."""
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    p = paper.open('A', 'BTCUSDT', 'LONG', 99.9, 100.0, 1.0, 1_790_000_000, dict(version='v9.0'))
    real = {'DOSUSDT': dict(symbol='DOSUSDT')}
    fake = SimpleNamespace(paper=paper, real=SimpleNamespace(state=dict(positions=real)))
    Engine.mark_exit(fake, dict(goal='h60', version='v9.0'))
    assert p['exit_by'] == dict(goal='h60', version='v9.0') and real['DOSUSDT']['exit_by']['goal'] == 'h60'
    Engine.mark_exit(fake, None)          # no model yet: nothing changes
    trade = paper.close('A', 'BTCUSDT', 100.5, 'AI_EXIT', 1_790_000_600)
    assert trade['exit_by']['goal'] == 'h60'


def test_paper_pauses_a_coin_after_any_close(tmp_path):
    """Owner 27.10: paper has no loss pause; after any close (stop, break-even, exit AI, manual) the coin waits
    pause_after_close_s (15 min) in that account only."""
    from backend.vivaly.paper import Paper, Store
    s = Settings()
    paper = Paper(Store(tmp_path / 'p.sqlite'), s)
    for reason in ('AI_EXIT', 'STOP', 'BREAKEVEN', 'MANUAL_CLOSE'):
        paper.pauses.clear()
        assert paper.open('A', 'XUSDT', 'LONG', 1.0, 1.0, 2.0, 1000.0, {})
        paper.close('A', 'XUSDT', 0.9, reason, 1300.0)               # a loss: still only 15 min
        assert paper.can_open('A', 'XUSDT', 2.0, 1300.0 + s.pause_after_close_s - 1)
        assert paper.can_open('A', 'XUSDT', 2.0, 1300.0 + s.pause_after_close_s + 1) is None
        assert paper.can_open('B', 'XUSDT', 2.0, 1301.0) is None


def test_stale_train_lock_of_a_gone_process_is_taken_over(tmp_path, monkeypatch):
    import os, subprocess, sys
    from backend.vivaly import train
    monkeypatch.setattr(train, 'LOCK', tmp_path / 'train.lock')
    p = subprocess.Popen([sys.executable, '-c', 'pass']); p.wait()          # a finished process: its PID is gone
    train.LOCK.write_text(str(p.pid), encoding='ascii')
    assert not train.lock_holder_alive()
    train.LOCK.write_text(str(os.getpid()), encoding='ascii')               # this process runs: lock is valid
    assert train.lock_holder_alive()
    train.LOCK.write_text('', encoding='ascii')                             # old lock without a PID: valid until 6 h old
    assert train.lock_holder_alive()
    old = train.time.time() - 7 * 3600
    os.utime(train.LOCK, (old, old))
    assert not train.lock_holder_alive()


def test_trailing_exit_goal_moves_the_paper_stop(paper):
    """Owner 27.10 (step 2): with a trailing goal live the exit AI picks the distance of its best hold value at the
    check minutes; every minute the stop follows the best price (only tighter, after_profit: from break-even on),
    break-even never loosens it, and a hit is booked as TRAIL."""
    import asyncio
    from types import SimpleNamespace
    from backend.vivaly import train
    from backend.vivaly.engine import Engine
    t0 = 1_790_000_100
    p = paper.open('A', 'XUSDT', 'LONG', 99.99, 100.01, 1.0, t0, dict(t=t0))
    names = ['m15_atr_14', 'f1']
    vec = np.array([0.004, 1.0], np.float32)

    class Booster:
        def predict(self, x):         # last column = menu distance: 0.3 % holds best
            return np.where(x[:, -1] == 0.3, 0.5, 0.1)

    e = Engine.__new__(Engine)
    now = [t0 + 300]
    quotes = {'XUSDT': dict(bid=101.0, ask=101.02, t=t0 + 300)}
    e.feed = SimpleNamespace(now=lambda: now[0], quotes=quotes)
    e.paper, e.store, e.pool, e.rings = paper, paper.store, None, {'XUSDT': None}
    e.settings = Settings(trail_min_costs=0.0)                   # the menu distances as they are (floor: below)
    e.real = SimpleNamespace(state=dict(positions={}))
    e.load_model = lambda: None
    e.market_row = lambda s: (names, vec, 101.0, now[0])
    e.model = dict(exit=Booster(), exit_threshold=0.2, exit_goal='trail_keep_profit_pct', version='v1.0',
                   exit_trail=dict(goal='trail_keep_profit_pct', mults=[0.3, 0.6], unit='pct', after_profit=True),
                   meta=dict(exit_names=names + train.STATE + ['trail_distance']))
    paper.mark(p, 100.2)                                          # best 100.2: 0.3 % behind is below break-even
    asyncio.run(e.exits(t0 + 300))
    assert p['trail'] == pytest.approx(0.003) and not p.get('trailed') and p['stop'] < 100
    paper.mark(p, 101.0)
    now[0] = quotes['XUSDT']['t'] = t0 + 360
    asyncio.run(e.exits(t0 + 360))                                # minute 6 (checked every minute up to EXIT_FAST)
    assert p['trailed'] and p['stop'] == pytest.approx(100.0 * (1 + (101.0 / 100.0 - 1) - 0.003), rel=1e-6)
    assert e.last_exit['decisions'][0]['action'] == 'TRAIL'
    stop = p['stop']
    paper.tick('XUSDT', 101.5, 101.52, t0 + 370)                  # +1R: no break-even since 19.11 (#342), the trailing stop stays
    assert not p['be_on'] and p['stop'] == stop
    (t,) = paper.tick('XUSDT', 100.5, 100.52, t0 + 380)
    assert t['reason'] == 'TRAIL' and t['pnl'] > 0
    # owner 28.10: the bot widens a menu distance to Settings.trail_floor (5 round-trip costs)
    e.settings = Settings()
    _, dist = e.trail_decision(e.model, names, vec, [0.0] * len(train.STATE))
    assert dist == pytest.approx(e.settings.trail_floor())


class _Const:
    """Stand-in exit model: the same hold value everywhere (trailing: the second distance is worth more)."""
    def __init__(self, value, per_mult=False):
        self.value, self.per_mult = value, per_mult

    def predict(self, X, num_threads=None):
        out = np.full(len(X), self.value, float)
        return out + X[:, -1] if self.per_mult else out


def test_entry_goals_learn_the_first_hour(tmp_path):
    """Owner 28.10: goals 1 and 2 learn the entry's first-hour trade (stop, break-even, market close after
    entry_label_min, no exit AI), goal 3 "+1 % within 15 min"; the scored trades stay the longer ones."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path, days=4)
    s = Settings(history_days=2, label_horizon_min=120, goal_horizon_min=240)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 5 * 3600, s, targets=train.TARGETS)
    n = len(data.time)
    idx = np.arange(n)
    lv = np.random.default_rng(1).integers(0, len(train.STOP_GRID_PCT), n)
    hour, hheld = data.tlabels['hour']['LONG'][idx, lv], data.theld['hour']['LONG'][idx, lv]
    ok = np.isfinite(hour)
    assert ok.sum() > 100 and hheld[ok].max() <= s.entry_label_min
    assert data.held['LONG'][idx, lv][np.isfinite(data.labels['LONG'][idx, lv])].max() > s.entry_label_min
    goal = data.target('LONG', idx, lv, 0.1, target='goal')
    np.testing.assert_allclose(goal[ok], hour[ok] - 0.1 * hheld[ok] / 60, rtol=1e-6)
    rel = data.target('LONG', idx, lv, 0.0, target='rel')
    market = data.hmarket['LONG'][idx, lv]
    np.testing.assert_allclose(rel[ok], (hour - market - s.round_trip_cost() * 100)[ok], rtol=1e-5, atol=1e-6)
    fast = data.target('SHORT', idx, lv, 0.0, target='fast')
    np.testing.assert_array_equal(fast, data.tlabels['fast']['SHORT'][idx, lv])
    p = data.path['LONG'][np.isfinite(data.path['LONG'][:, 0])]
    assert len(p) > 100 and (p[:, 0] >= 0).mean() > 0.95 and (p[:, 1] <= 0).all()
    assert p[:, 2].min() >= 1 and p[:, 2].max() <= s.entry_label_min


def test_hour_path_best_price_drawdown_before_it_and_minute():
    """labels.hour_path: best price within the minutes, the worst one before it (not after) and its minute."""
    x = np.full((10, len(C)), np.nan)
    close = np.array([100, 100, 99, 98, 103, 101, 90, 100, 100, 100], float)
    x[:, C['open']] = x[:, C['close']] = close
    x[:, C['high']], x[:, C['low']] = close + 0.5, close - 0.5
    got = labels.hour_path(x, np.array([0, 7]), 6)
    np.testing.assert_allclose(got['LONG'][0], [3.5, -2.5, 4])       # 103.5 at minute 4, 97.5 before it (not 89.5)
    np.testing.assert_allclose(got['SHORT'][0], [10.5, -3.5, 6])     # 89.5 at minute 6, 103.5 before it
    assert np.isnan(got['LONG'][1]).all()                             # path past the data


def test_test_exit_ai_learns_only_before_the_test(tmp_path, monkeypatch):
    """The 48 h test is closed by the champion's exit goal trained again only on trades that end before it."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path, days=4)
    s = Settings(history_days=2, label_horizon_min=120, goal_horizon_min=240)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 5 * 3600, s, targets=train.TARGETS)
    seen, model = [], (_Const(1.0), data.names + train.STATE, 0.0, None)

    def fake(data_, champ, settings, rng, lo, hi, end_data):
        seen.append((lo, hi))
        return model

    monkeypatch.setattr(train, 'unseen_exit', fake)
    champ = (None, object(), dict(exit_goal='whole'))
    rep = train.test_exit_ai(data, champ, model, s, np.random.default_rng(3), end, end - 3600)
    assert 'error' not in rep and seen == [(-np.inf, end - 3600)] and data.test_exit is model
    assert train.test_exit_ai(data, None, None, s, np.random.default_rng(3), end, end - 3600)['exit'] == train.RULE_GOAL
    assert data.test_exit is None


def test_exit_paths_and_replay_in_processes_equal_one_process(tmp_path, monkeypatch):
    """Owner 27.10 (speed): exit_test (the trades' paths) and exit_replay (trades closed by the exit AI, plain and
    trailing) run their coins in the kept coin_map processes; the results equal one process."""
    from backend.vivaly import train
    store, syms, end = synthetic_store(tmp_path, coins=4, days=4)
    s = Settings(history_days=2, label_horizon_min=120, goal_horizon_min=240)
    data = train.Dataset(store, syms, end - 2 * 86400, end - 5 * 3600, s, targets=train.TARGETS)
    trail = dict(goal='trail_keep_entry_pct', mults=[0.3, 0.6], unit='pct', after_profit=False)
    mask = data.time + s.exit_trade_min * 60 <= end

    def run():
        wins = []
        ex = train.exit_test(data, None, None, mask, s, np.random.default_rng(4), 0.5, wins)
        names = train.exit_matrix(data, ex[0][:1], ex[1][:1])[0]       # the exit AI's inputs (no cross-section)
        rng = np.random.default_rng(6)
        rows = np.sort(rng.choice(len(data.time), 300, replace=False))
        side = rng.choice([1, -1], 300)
        level = rng.integers(0, len(train.STOP_GRID_PCT), 300)
        plain = train.exit_replay(data, rows, side, level, (_Const(-0.5), names, 0.0, None), s)
        trailed = train.exit_replay(data, rows, side, level,
                                    (_Const(1.0, per_mult=True), names + ['trail_distance'], 0.0, trail), s)
        return ex, wins, plain, trailed

    monkeypatch.setattr(train, 'PARALLEL_MIN_COINS', 2)
    monkeypatch.setattr(train, 'threads', lambda: 3)
    many = run()
    monkeypatch.setattr(train, 'threads', lambda: 1)
    one = run()
    (ex_m, w_m, p_m, t_m), (ex_o, w_o, p_o, t_o) = many, one
    assert len(ex_o[4]) > 50 and [r[0] for r in ex_m[0]] == [r[0] for r in ex_o[0]]
    for a, b in zip(ex_m[1:], ex_o[1:]):
        if isinstance(a, list):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(a, b)
    for x, y in zip(w_m, w_o):
        np.testing.assert_array_equal(x, y)
    for a, b in ((p_m, p_o), (t_m, t_o)):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(p_o[0], t_o[0], equal_nan=True)   # the two exit AIs closed trades differently


def test_training_started_by_hand_shows_as_running(tmp_path, monkeypatch):
    """Owner 27.10: a training the scanner did not start (by hand, or left from before a restart) holds train.lock; the
    page shows it as running and the scanner does not start another one beside it."""
    import asyncio, os
    from backend.vivaly import engine, train
    from backend.vivaly.config import Settings
    monkeypatch.setattr(train, 'LOCK', tmp_path / 'train.lock')
    monkeypatch.setattr(train, 'LONG_REPORT', tmp_path / 'long.json')
    monkeypatch.setattr(train, 'REPORT', tmp_path / 'training.json')
    eng = object.__new__(engine.Engine)
    eng.trainer, eng.settings, eng.deep, eng.errors = None, Settings(), {}, {}
    eng.backfill = dict(state='READY')
    eng.training = dict(running=False, last_start=None, last_report=None, kind='long')
    started = []
    eng.flush = lambda: started.append(1)

    class Stop(Exception):
        pass

    async def stop(_):
        raise Stop

    monkeypatch.setattr(engine.asyncio, 'sleep', stop)
    train.LOCK.write_text(str(os.getpid()), encoding='ascii')
    try:
        asyncio.run(eng.trainer_loop())
    except Stop:
        pass
    assert eng.training['running'] and eng.training['outside'] and eng.training['kind'] == 'hourly'
    assert not started and eng.trainer is None, eng.errors


def test_training_pause_button_stops_only_training(tmp_path, monkeypatch):
    """Owner 30.10 22:34 PC: «Пауза обучения» in the panel stops the running training and starts no new one while the
    flag exists (it survives a restart); trading is not touched. «Продолжить обучение» deletes the flag."""
    import asyncio, subprocess, sys
    from backend.vivaly import engine, train
    from backend.vivaly.config import Settings
    monkeypatch.setattr(engine, 'TRAIN_PAUSE', tmp_path / 'train_pause.flag')
    monkeypatch.setattr(engine, 'PAUSE', tmp_path / 'pause.flag')
    for name, file in (('LOCK', 'train.lock'), ('PROGRESS', 'p.json'), ('LONG_REPORT', 'long.json'), ('REPORT', 'training.json')):
        monkeypatch.setattr(train, name, tmp_path / file)
    events = []
    eng = object.__new__(engine.Engine)
    eng.settings, eng.deep, eng.errors = Settings(), {}, {}
    eng.backfill = dict(state='READY')
    eng.store = type('S', (), {'event': lambda self, kind, body: events.append(kind)})()
    eng.training = dict(running=True, last_start=None, last_report=None)
    eng.trainer = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    train.PROGRESS.write_text('{}', encoding='utf8')
    out = eng.pause_training(True)
    assert out['stopped'] and eng.trainer is None and engine.TRAIN_PAUSE.exists() and not train.PROGRESS.exists()
    assert events == ['TRAIN_STOPPED'] and not eng.training['running']
    started = []
    eng.flush = lambda: started.append(1)

    class Stop(Exception):
        pass

    async def stop(_):
        raise Stop

    monkeypatch.setattr(engine.asyncio, 'sleep', stop)
    try:
        asyncio.run(eng.trainer_loop())          # due (never trained), but paused
    except Stop:
        pass
    assert not started and eng.training['train_paused'] and eng.training['train_paused_since'], eng.errors
    assert not eng.pause_training(False)['stopped'] and not engine.TRAIN_PAUSE.exists()
    monkeypatch.setattr(engine.subprocess, 'Popen', lambda *a, **k: type('P', (), {'poll': lambda self: None})())
    try:
        asyncio.run(eng.trainer_loop())
    except Stop:
        pass
    assert started and not eng.training['train_paused'], eng.errors


def test_train_now_starts_the_hourly_training_at_once_owner_2_11(tmp_path, monkeypatch):
    # owner 2.11 01:18 PC: «Обучить сейчас»: the flag makes the next loop start a training although the hour is not over
    import asyncio, time
    from backend.vivaly import engine, train
    monkeypatch.setattr(engine, 'HOME', tmp_path)
    for name in ('PAUSE', 'TRAIN_PAUSE', 'TRAIN_NOW'):
        monkeypatch.setattr(engine, name, tmp_path / f'{name}.flag')
    for name, file in (('LOCK', 'train.lock'), ('PROGRESS', 'p.json'), ('LONG_REPORT', 'long.json'), ('REPORT', 'training.json')):
        monkeypatch.setattr(train, name, tmp_path / file)
    monkeypatch.setattr(train, 'lock_holder_alive', lambda: False)
    events = []
    eng = object.__new__(engine.Engine)
    eng.settings, eng.deep, eng.errors = Settings(), {}, {}
    eng.backfill = dict(state='READY')
    eng.store = type('S', (), {'event': lambda self, kind, body: events.append(kind)})()
    eng.training = dict(running=False, last_start=time.time() - 60, last_report=None)     # trained a minute ago
    eng.trainer = None
    eng.flush = lambda: None
    started = []
    monkeypatch.setattr(engine.subprocess, 'Popen', lambda *a, **k: started.append(a[0]) or type('P', (), {'poll': lambda self: None, 'pid': 1})())

    class Stop(Exception):
        pass

    async def stop(_):
        raise Stop

    monkeypatch.setattr(engine.asyncio, 'sleep', stop)
    try:
        asyncio.run(eng.trainer_loop())
    except Stop:
        pass
    assert not started and not eng.training['requested'], eng.errors         # not due: the hour is not over
    out = eng.train_now()
    assert out['requested'] and engine.TRAIN_NOW.exists() and events == ['TRAIN_REQUESTED'] and eng.training['requested']
    try:
        asyncio.run(eng.trainer_loop())
    except Stop:
        pass
    assert len(started) == 1 and '--year' not in started[0] and not engine.TRAIN_NOW.exists(), eng.errors
    assert not eng.training['requested'] and eng.training['last_start'] >= time.time() - 5
    eng.training['running'] = True
    assert not eng.train_now()['requested'] and not engine.TRAIN_NOW.exists()     # one is running: nothing to ask
    eng.training['running'] = False
    eng.training['train_paused'] = True
    assert eng.train_now().get('paused') and not engine.TRAIN_NOW.exists()


def test_trailing_stop_is_never_closer_than_five_round_trip_costs():
    """Owner 28.10: a trailing distance of the exit AI is widened to Settings.trail_floor (5 x 0.21 % = 1.05 %) in the
    labels and in the bot (0.3-0.6 % closed most trades within minutes on noise)."""
    s = Settings()
    assert s.trail_floor() == pytest.approx(5 * s.round_trip_cost()) and s.trail_floor() == pytest.approx(0.0105)
    w = np.zeros((1, 60, 3), np.float32)
    up = np.r_[np.linspace(0, 0.03, 20), np.linspace(0.03, -0.02, 40)]
    w[0, :, 0], w[0, :, 1], w[0, :, 2] = up + 0.0005, up - 0.0005, up
    one = lambda trail, floor: labels.trail_sim(w, np.array([0]), np.array([0]), np.array([-np.inf]),
                                                np.array([-0.03]), 0.05, 0.002, trail, False, min_trail=floor)[0][0]
    assert one(0.004, 0.0) == pytest.approx(0.0305 - 0.004, abs=0.0006)
    assert one(0.004, s.trail_floor()) == pytest.approx(0.0305 - 0.0105, abs=0.0006)    # widened to the floor
    assert one(0.02, s.trail_floor()) == pytest.approx(0.0305 - 0.02, abs=0.0006)       # wider ones stay
    # a distance set by the AI at a check is widened too
    res, _ = labels.trail_sim(w, np.array([0]), np.array([0]), np.array([-np.inf]), np.array([-0.03]), 0.05, 0.002,
                              np.inf, False, lambda live, m: (np.zeros(len(live), bool), np.full(len(live), 0.003)),
                              min_trail=s.trail_floor())
    assert res[0] == pytest.approx(0.0305 - 0.0105, abs=0.0006)


def test_new_model_closes_old_paper_and_real_trades(paper):
    """Owner 28.10: a new entry model closes the open trades of older models at market (MODEL_CHANGE, no coin pause),
    paper and real; 'recipe' closes only when another recipe took over, 'off' never."""
    import asyncio
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    t0 = 1_790_000_100
    paper.open('A', 'XUSDT', 'LONG', 99.99, 100.01, 1.0, t0, dict(model='m1', recipe='d14', version='v1.0'))
    paper.open('A', 'YUSDT', 'SHORT', 49.99, 50.01, 1.0, t0, dict(model='m2', recipe='d14', version='v1.1'))
    paper.open('B', 'XUSDT', 'LONG', 99.99, 100.01, 1.0, t0, dict(model='m2', recipe='d14', version='v1.1'))
    asked = []

    async def ai_close(sym, reason):
        asked.append((sym, reason))

    e = Engine.__new__(Engine)
    quotes = {'XUSDT': dict(bid=101.0, ask=101.02, t=t0 + 300), 'YUSDT': dict(bid=49.0, ask=49.02, t=t0 + 300)}
    e.feed = SimpleNamespace(now=lambda: t0 + 300, quotes=quotes)
    e.paper, e.store, e.errors = paper, paper.store, {}
    e.real = SimpleNamespace(state=dict(positions={'ZUSDT': dict(decision=dict(model='m1', recipe='d14')),
                                                   'WUSDT': dict(decision=dict(model='m2', recipe='d14'))}),
                             armed=True, client=object(), ai_close=ai_close)
    e.model = dict(id='m2', recipe='d14', version='v1.1')
    e.settings = Settings(new_model_close='off')
    assert asyncio.run(e.retire_old_trades()) == [] and not asked
    e.settings = Settings(new_model_close='recipe')
    assert asyncio.run(e.retire_old_trades()) == []                  # same recipe retrained: trades stay
    assert Settings().new_model_close == 'off' and not Settings().new_model_close_real   # owner 29.10: off by default
    e.settings = Settings(new_model_close='version', new_model_close_real=True)   # every new model
    out = asyncio.run(e.retire_old_trades())
    assert [(o['account'], o['symbol']) for o in out] == [('A', 'XUSDT'), ('REAL', 'ZUSDT')]
    assert asked == [('ZUSDT', 'MODEL_CHANGE')]
    assert paper.open_symbols() == {'XUSDT', 'YUSDT'} and 'XUSDT' not in paper.positions['A']
    closed = paper.store.trades('A')[0]
    assert closed['reason'] == 'MODEL_CHANGE' and closed['exit'] == pytest.approx(101.0 * (1 - paper.settings.slippage))
    assert not paper.paused('A', 'XUSDT', t0 + 301)                  # the new model may open the coin again at once
    e.model = dict(id='m3', recipe='goal_d14', version='v2.0')
    e.settings, asked[:] = Settings(new_model_close='recipe', new_model_close_real=False), []
    out = asyncio.run(e.retire_old_trades())
    assert len(out) == 2 and not paper.open_symbols() and not asked   # real left alone when switched off


def test_training_progress_expects_the_median_of_recent_runs(tmp_path, monkeypatch):
    """Owner 28.10: the panel's time left comes from the last hourly runs (long runs and runs without exit skipped)."""
    from backend.vivaly import train
    monkeypatch.setattr(train, 'HISTORY', tmp_path / 'h.jsonl')
    monkeypatch.setattr(train, 'PROGRESS', tmp_path / 'p.json')
    monkeypatch.setattr(train, 'HOME', tmp_path)
    runs = [dict(kind='hourly', timing=dict(data=100 + i, entry=900 + 10 * i, exit=1100 + 20 * i)) for i in range(8)]
    runs += [dict(kind='long', timing=dict(entry=5000, exit=6000)), dict(kind='hourly', error='no data')]
    (tmp_path / 'h.jsonl').write_text('junk\n' + ''.join(json.dumps(r) + '\n' for r in runs), encoding='utf8')
    e = train.expected_phases('hourly')
    assert e['runs'] == 6 and e['entry'] == 945 and e['exit'] == 245 and e['data'] == 104.5
    train.progress('entry', 0, 4, 'data', kind='hourly')
    train.progress('exit', 1, 3, 'whole')
    p = train.read_progress()
    assert p['phase'] == 'exit' and p['phases']['entry']['done'] >= p['phases']['entry']['started']
    assert 'done' not in p['phases']['exit'] and p['expected']['runs'] == 6


def test_archive_rows_move_later_live_stays():
    from backend.vivaly import features
    rows = np.full((40, len(COLS)), np.nan)
    rows[0:30:5, C['oi_value']] = np.arange(1.0, 7.0)        # archive grid: lone rows every 5 minutes (0, 5 .. 25)
    rows[0:30:5, C['top_pos_ratio']] = 2.0
    rows[32:, C['oi_value']] = 50.0                          # live minutes: a value every minute
    out = features.archive_rows_later(rows.copy(), 5)
    oi = out[:, C['oi_value']]
    assert np.isnan(oi[0]) and oi[5] == 1 and oi[25] == 5 and oi[30] == 6
    assert (oi[32:] == 50).all()                             # live untouched, never overwritten
    assert out[5, C['top_pos_ratio']] == 2 and np.isnan(out[0, C['top_pos_ratio']])
    end = features.archive_rows_later(rows[:28].copy(), 5)   # the row of minute 25 belongs past the window end
    assert end[25, C['oi_value']] == 5 and 6 not in end[:, C['oi_value']]
    assert features.archive_rows_later(rows.copy(), -4)[1, C['oi_value']] == 2


def test_oi_chg5_same_on_5_and_6_minute_steps():
    from backend.vivaly import features
    five = np.repeat([100.0, 110.0, 121.0, 133.1], 5)
    six = np.repeat([100.0, 110.0, 121.0, 133.1], 6)
    a, b = features.last_step_change(five), features.last_step_change(six)
    assert np.isnan(a[:5]).all() and np.isnan(b[:6]).all()
    assert np.allclose(a[5:], np.log(1.1)) and np.allclose(b[6:], np.log(1.1))
    old = np.log(six / np.r_[np.full(5, np.nan), six[:-5]])
    assert (old[6:] == 0).sum() > 0                          # «5 rows back» gave 0 on a 6-minute step
    stuck = features.last_step_change(np.r_[100.0, np.full(15, 110.0)])
    assert stuck[1] == np.log(1.1) and stuck[-1] == 0        # no new value for >10 minutes = no change
    hole = features.last_step_change(np.r_[100.0, 110.0, np.nan, 110.0, 110.0])
    assert np.isnan(hole[3:]).all()
