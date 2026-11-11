"""«Скальп 15» (owner 28.10.2026): entry label, exit cards, the training run, paper and real rules."""
import json
import pytest
import numpy as np
from backend.vivaly.bars import BarStore, COLS, C
from backend.vivaly.config import Settings
from vivaly_defaults import OLD, PLAN_1_11, defaults
from backend.vivaly import ladder, scalp, train
from test_vivaly import walk


@pytest.fixture(autouse=True)
def scalp_mode(request):
    """These tests cover «Скальп 15» (back since PR #236): run them in 'scalp15' mode, with the rules before the owner's
    1.11 plan (vivaly_defaults.OLD) unless marked new_defaults."""
    new = request.node.get_closest_marker('new_defaults')
    rr = request.node.get_closest_marker('rr_defaults')         # owner 2.11 «1 к 3»: today's defaults
    values = ({'entry_mode': 'scalp15'} if rr else dict(PLAN_1_11, entry_mode='scalp15') if new else
              dict(OLD, entry_mode='scalp15'))
    with defaults(values, real_pause=None if (new or rr) else 900):
        yield


def flat(n=200, price=100.0):
    t = 1_790_000_000 // 86400 * 86400 + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    for k in ('open', 'high', 'low', 'close'):
        x[:, C[k]] = price
    x[:, C['spread_bps']] = 0.0
    return t, x


def test_entry_label_15_minutes_and_penalties():
    s = Settings()
    cost = s.round_trip_cost() * 100
    t, x = flat()
    x[11:, C['close']] = x[11:, C['open']] = x[11:, C['high']] = x[11:, C['low']] = 101.0   # +1 % after the entry
    lab = scalp.entry_labels(t, x, x, np.array([10]), np.array([2.0]), s)
    net, y, held, best, worst = lab['LONG']
    assert np.isclose(net[0], 1.0 - cost, atol=1e-4) and np.isclose(y[0], net[0]) and held[0] == 15
    assert np.isclose(best[0], 1.0 - cost, atol=1e-4) and np.isclose(worst[0], 1.0 - cost, atol=1e-4)
    net, y, held, best, worst = lab['SHORT']                         # a loss without the stop: x2
    assert np.isclose(net[0], -1.0 - cost, atol=1e-4) and np.isclose(y[0], 2 * net[0], atol=1e-4)
    t, x = flat()
    x[13, C['low']] = 97.0                               # the long's 2 % stop at minute 3: x3
    net, y, held, best, worst = scalp.entry_labels(t, x, x, np.array([10]), np.array([2.0]), s)['LONG']
    assert np.isclose(worst[0], net[0], atol=1e-4) and np.isclose(best[0], -cost, atol=1e-4)   # a stop: worst = its loss
    assert held[0] == 3 and np.isclose(net[0], -2.0 - cost, atol=1e-4) and np.isclose(y[0], 3 * net[0], atol=1e-4)
    t, x = flat()
    x[14, C['close']] = np.nan                           # an unknown minute inside the 15: no label
    assert np.isnan(scalp.entry_labels(t, x, x, np.array([10]), np.array([2.0]), s)['LONG'][0][0])


def test_stop_from_atr_is_clipped():
    s = Settings()
    got = scalp.stop_pct(np.array([0.0001, 0.01, 0.2, np.nan]), Settings(scalp_skip_stop_pct=None))
    assert np.allclose(got[:3], [0.4, 2.0, 10.0]) and np.isnan(got[3])


def test_stop_wider_than_8_pct_is_not_traded():
    # owner 29.10: 2 x ATR15 above 8 % -> NaN: no entry (paper, real) and the row is left out of training and the tests
    got = scalp.stop_pct(np.array([0.039, 0.04, 0.0401, 0.2]), Settings())
    assert np.allclose(got[:2], [7.8, 8.0]) and np.isnan(got[2:]).all()


def test_portfolio_three_slots_one_trade_per_coin_and_pause():
    s = Settings(scalp_positions=3)                     # paper has 10 slots since 28.10; the rule is the same
    times = np.array([0, 0, 0, 0, 0, 60, 900 + 60, 2000])
    syms = np.array(['A', 'A', 'B', 'C', 'D', 'E', 'A', 'A'])
    value = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.9, 0.9, 0.9])
    minutes = np.full(len(times), 15)
    taken = scalp.portfolio(times, syms, value, minutes, s, 0.5)
    # three at 0 (A once), none at 60 (full), A again only after its trade + 15 min pause (900 + 900 s)
    assert list(taken) == [0, 2, 3, 7]
    # owner 1.11: no pause -> A again right after its trade (60 s) ends
    taken = scalp.portfolio(times, syms, value, minutes, Settings(scalp_positions=3, pause_after_close_s=0), 0.5)
    assert list(taken) == [0, 2, 3, 6, 7]


def test_exit_cards_hold_minus_close_with_penalties(tmp_path):
    s = Settings(history_days=1)
    store = BarStore(tmp_path)
    t, x = flat(3 * 1440)
    up = np.arange(len(t)) > 2000
    for k in ('open', 'high', 'low', 'close'):
        x[up, C[k]] = 102.0                            # +2 % after minute 2000
    x[:, C['volume']] = x[:, C['quote_volume']] = 1.0
    store.write('XUSDT', t, x)
    span = (int(t[0]), int(t[-1]) + 60)
    item = ('XUSDT', np.array([t[1990] + 60]), np.array([1.0]), np.array([1.0]), np.array([0.7]), np.array([0]))
    got = scalp.exit_coin(item, store, span, s, {'btc': None, 'eth': None})
    names, f, state, label, tid, minute, now, hold, stopped = got
    assert len(minute) == len(scalp.EXIT_STEPS) and not stopped.any()
    early = minute < 10                                  # before the jump: closing misses +2 % -> positive label
    assert (label[early] > 0).all() and np.allclose(label[minute >= 11], 0, atol=1e-4)
    assert np.allclose(state[:, scalp.EXIT_STATE.index('pos_entry_pred')], 0.7)
    assert len(names) == f.shape[1]


def held_case(tmp_path, name, price, stop):
    s = Settings(history_days=1)
    store = BarStore(tmp_path)
    t, x = flat(3 * 1440)
    for k in ('open', 'high', 'low', 'close'):
        x[np.arange(len(t)) > 2000, C[k]] = price
    x[:, C['volume']] = x[:, C['quote_volume']] = 1.0
    store.write(name, t, x)
    item = (name, np.array([t[1990] + 60]), np.array([1.0]), np.array([stop]), np.array([0.1]), np.array([0]))
    return scalp.exit_coin(item, store, (int(t[0]), int(t[-1]) + 60), s, {'btc': None, 'eth': None})


def test_exit_held_loss_grows_with_size_owner_31_10(tmp_path):
    # owner 31.10: a held loss x1, from 1 % x2, from 3 % x3, from 4 % x4; missed upside x2 / x3, into the stop at least x3
    assert (scalp.EXIT_MISSED_MULT, scalp.EXIT_MISSED_BIG_MULT, scalp.EXIT_STOP_MULT) == (2, 3, 3)
    for name, price, mult in (('AUSDT', 99.5, 1.0), ('BUSDT', 98.5, 2.0), ('CUSDT', 96.5, 3.0), ('DUSDT', 95.0, 4.0)):
        names, f, state, label, tid, minute, now, hold, stopped = held_case(tmp_path, name, price, 8.0)
        early = minute < 10
        assert not stopped.any() and (label[early] < 0).all()
        assert np.allclose(label[early], mult * (hold - now)[early], atol=1e-3)
    names, f, state, label, tid, minute, now, hold, stopped = held_case(tmp_path, 'EUSDT', 98.5, 1.2)
    assert stopped.all() and np.allclose(label, 3 * (hold - now), atol=1e-3)          # x2 by size, x3 as a stop
    names, f, state, label, tid, minute, now, hold, stopped = held_case(tmp_path, 'FUSDT', 94.0, 5.0)
    assert stopped.all() and np.allclose(label, 4 * (hold - now), atol=1e-3)          # above 4 % the stop gets x4 too
    assert scalp.exit_penalty(Settings()) == dict(missed=2.0, missed_big=3.0, missed_big_pct=2.0, held_loss=1.0,
                                        held_edges=[1.0, 3.0, 4.0], held_mults=[1.0, 2.0, 3.0, 4.0], stop=3.0)
    assert list(scalp.held_mult(np.array([0.5, 1.0, 2.9, 3.0, 3.9, 4.0, 9.0]), Settings())) == [1, 2, 2, 3, 3, 4, 4]


def test_live_only_features_need_80_pct_of_rows():
    # owner 29.10: book / liquidation / premium features only when known on >= 80 % of the rows, the rest from 50 %
    n = 1000
    m = np.full((n, 5), 1.0, np.float32)
    m[:300, 0] = np.nan                                 # book_ 70 % -> out
    m[:150, 1] = np.nan                                 # liq_ 85 % -> in
    m[:300, 2] = np.nan                                 # premium_ 70 % -> out
    m[:400, 3] = np.nan                                 # ordinary 60 % -> in
    m[:600, 4] = np.nan                                 # ordinary 40 % -> out
    names = ['book_imb_top20', 'liq_long_60', 'premium_bps', 'oi_chg_5', 'funding_z_7d']
    assert train.select(names, m, np.random.default_rng(0)) == ['liq_long_60', 'oi_chg_5']
    # owner 29.10: the B versions take them from scalp.BOOK_MIN_FINITE (the ordinary ones still need 50 %)
    m[:990, 1] = np.nan                                 # liq_ 1 % -> out even for B
    got = train.select(names, m, np.random.default_rng(0), live_min=scalp.BOOK_MIN_FINITE)
    assert got == ['book_imb_top20', 'premium_bps', 'oi_chg_5']
    # owner 29.10 21:37 PC: the versions 7 / 14 / 30 and the exit AI take them from 2 % too
    assert Settings().scalp_live_min_finite == scalp.BOOK_MIN_FINITE


class Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X, num_threads=1):
        return np.full(len(X), self.v)


def test_test_held_by_the_exit_ai(tmp_path, monkeypatch):
    # owner 29.10: the 48 h test also holds the trades like the bot: until the exit AI says close, the stop or minute 60
    s = Settings(history_days=1, scalp_every_min=1, scalp_positions=2)
    store = BarStore(tmp_path)
    syms = ['BTCUSDT', 'ETHUSDT', 'XUSDT']
    for k, sym in enumerate(syms):
        t, x = walk(6 * 1440, seed=k + 1)
        x[:, C['spread_bps']] = 0.0
        store.write(sym, t, x)
    start, end = int(t[3000]), int(t[6000])
    data = scalp.Data(store, syms, None, start, end, s)
    names = data.names[:5] + scalp.EXIT_STATE
    row = int(np.flatnonzero((data.symbol == 'XUSDT') & np.isfinite(data.stop))[10])
    close = scalp.ExitHold(data, Const(-1.0), names, s).trade(row, 1.0, 0.3)
    keep = scalp.ExitHold(data, Const(1.0), names, s).trade(row, 1.0, 0.3)
    assert close[1] == 5 and 1 <= keep[1] <= scalp.EXIT_MAX_MIN   # closes at minute 5 (owner 29.10: not before) / end or stop
    if keep[1] == scalp.EXIT_MAX_MIN:
        sym_t, raw = store.load('XUSDT', *data.span)
        a = int(data.minute[row])
        entry = raw[a, C['close']]
        assert np.isclose(keep[0], (raw[a + scalp.EXIT_MAX_MIN, C['close']] / entry - 1 - s.round_trip_cost()) * 100, atol=1e-3)
    last = int(np.flatnonzero(data.symbol == 'XUSDT')[-5])
    assert scalp.ExitHold(data, Const(1.0), names, s).trade(last, 1.0, 0.3) is None   # its hour is past the test rows
    r = np.flatnonzero((data.symbol == 'XUSDT') & np.isfinite(data.stop))[:300]
    cand = dict(row=r, side=np.ones(len(r)), pred=np.linspace(-0.5, 0.5, len(r)))
    res = scalp.exit_hold_check(scalp.ExitHold(data, Const(-1.0), names, s), data, cand, s, 0.0, True)
    assert res['trades'] > 0 and res['minutes'] == 5 and res['ai_closed'] == res['trades'] and res['above']
    # one coin: each trade waits for the previous one (5 minutes) plus the 15-minute coin pause, above 0 only
    assert res['trades'] <= len(r) // 2 // 20 + 1
    # owner 30.10: the entry champion's check, like an O account: the evaluator picks the candidates, the exit AI closes
    hold = scalp.ExitHold(data, Const(-1.0), names, s)
    monkeypatch.setattr(scalp, 'eval_score', lambda *a, **k: None)
    assert scalp.eval_hold(object(), data, cand, hold, s) is None                  # a feature is not computed
    assert scalp.eval_hold(None, data, cand, hold, s)['trades'] > 0                # no evaluator: all candidates
    monkeypatch.setattr(scalp, 'eval_score', lambda b, n, m, rows, *a, **k: np.full(len(rows), -1.0))
    assert scalp.eval_hold(object(), data, cand, hold, s)['trades'] == 0           # it passes nothing
    monkeypatch.setattr(scalp, 'eval_score', lambda b, n, m, rows, *a, **k: np.full(len(rows), 1.0))
    got = scalp.eval_hold(object(), data, cand, hold, s)
    assert got['trades'] > 0 and got['hold'] == 'exit_ai' and got['above']
    judged = scalp.entry_held(dict(trades=99, mean=9.0, deposit_pct=9.0, k_plus=0.5), got)
    assert judged['trades'] == got['trades'] and judged['deposit_pct'] == got['deposit_pct'] and judged['k_plus'] == 0.5
    # owner 2.11 (00:37 PC): the evaluator's threshold is picked for scalp_eval_min_per_day trades a day on the check
    monkeypatch.setattr(scalp, 'eval_score', lambda b, n, m, rows, *a, **k: np.linspace(-0.5, -0.05, len(rows)))
    s2 = Settings(history_days=1, scalp_every_min=1, scalp_positions=2, scalp_eval_min_per_day=1, scalp_eval_min_pct=0.0)
    checks = {7: (None, None, cand)}
    picked, res = scalp.eval_threshold(object(), data, checks, hold, s2)
    assert picked['need'] == 2 and picked['value'] < 0.0 and res['trades'] >= 2 and res['variants'][7]['threshold'] == picked['value']
    assert scalp.eval_check(object(), data, checks, hold, s2)['trades'] == 0           # the fixed threshold 0: nothing
    assert scalp.eval_threshold(object(), data, checks, hold, Settings(scalp_eval_min_per_day=None)) == (None, None)
    assert scalp.eval_threshold(None, data, checks, hold, s2) == (None, None)


def test_entry_predict_in_pieces(monkeypatch):
    # 29.10: the PC ran out of memory on one 250k-row copy; pieces give the same predictions
    rng = np.random.default_rng(0)
    m = rng.normal(size=(1000, 4)).astype(np.float32)
    stop = rng.uniform(0.5, 3, 1000)
    X = np.vstack([np.hstack([m, np.full((1000, 1), sg), stop[:, None]]) for sg in (1.0, -1.0)])
    y = X[:, 0] + X[:, 4] * X[:, 1]
    names = ['a', 'b', 'c', 'd'] + scalp.ENTRY_EXTRA
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    booster = scalp.fit(X, y, names)
    whole = scalp.predict(booster, names, names[:4], m, stop)
    monkeypatch.setattr(scalp, 'PREDICT_ROWS', 300)
    assert np.allclose(scalp.predict(booster, names, names[:4], m, stop), whole) and whole.shape == (1000, 2)
    # 30.10: rows= predicts those rows of the matrix without copying it whole first; the same numbers
    rows = np.sort(rng.choice(1000, 400, replace=False))
    assert np.allclose(scalp.predict(booster, names, names[:4], m, stop[rows], rows=rows), whole[rows])
    assert scalp.predict(booster, names, names[:4], m, stop[:0], rows=rows[:0]).shape == (0, 2)


def test_training_rows_without_a_copy_give_the_same_model(monkeypatch):
    # owner 30.10 (memory): LightGBM reads the rows through TrainRows; the very same model as from the copy they replace
    rng = np.random.default_rng(1)
    m = rng.normal(size=(6000, 5)).astype(np.float32)
    m[rng.random(m.shape) < 0.05] = np.nan
    m[rng.random(m.shape) < 0.2] = 0.0
    stop = rng.uniform(0.5, 3, 6000).astype(np.float32)
    keep = np.sort(rng.choice(6000, 5000, replace=False))
    sides = [(keep[:4000], 1.0), (keep[1000:], -1.0)]
    cols = np.array([0, 1, 3, 4])
    rows = scalp.TrainRows(m, stop, sides, cols)
    X = np.vstack([np.column_stack([m[np.ix_(r, cols)], np.full(len(r), sg), stop[r]]) for r, sg in sides]).astype(np.float32)
    assert len(rows) == len(X) and np.array_equal(rows[0:len(X)], X, equal_nan=True)
    assert np.array_equal(rows[len(X) - 1], X[-1], equal_nan=True) and rows[3].dtype == np.float64
    y = np.nan_to_num(X[:, 0]) * X[:, 4] + rng.normal(size=len(X))
    names = ['a', 'b', 'c', 'd'] + scalp.ENTRY_EXTRA
    monkeypatch.setattr(scalp, 'ROUNDS', 15)
    monkeypatch.setattr(scalp, 'PARAMS', dict(scalp.PARAMS, min_data_in_leaf=20))
    tree = lambda b: b.model_to_string().split('feature_importances')[0]
    assert tree(scalp.fit(rows, y, names)) == tree(scalp.fit(X, y, names))


def test_exit_cards_without_a_copy_give_the_same_model(monkeypatch):
    # owner 30.10 (memory): exit_fit by rows of the cards = the same model as from the old copy of those rows
    rng = np.random.default_rng(2)
    f = rng.normal(size=(5000, 6)).astype(np.float32)
    f[rng.random(f.shape) < 0.05] = np.nan
    state = rng.normal(size=(5000, len(scalp.EXIT_STATE))).astype(np.float32)
    label = np.nan_to_num(f[:, 0]) * state[:, 0] + rng.normal(size=5000)
    cards = dict(features=f, state=state, label=label, names=[f'f{i}' for i in range(6)])
    rows = np.sort(rng.choice(5000, 3000, replace=False))
    monkeypatch.setattr(scalp, 'ROUNDS', 15)
    monkeypatch.setattr(scalp, 'PARAMS', dict(scalp.PARAMS, min_data_in_leaf=20))
    b1, n1 = scalp.exit_fit(cards, np.random.default_rng(9), rows=rows)
    use = [n for n in train.select(cards['names'], f[rows], np.random.default_rng(9))]
    cols = train.columns(cards['names'], use)
    b2 = scalp.fit(np.hstack([f[rows][:, cols], state[rows]]), np.clip(label[rows], *scalp.LABEL_CLIP), use + scalp.EXIT_STATE)
    assert n1 == use + scalp.EXIT_STATE
    tree = lambda b: b.model_to_string().split('feature_importances')[0]
    assert tree(b1) == tree(b2)


def test_data_keeps_the_evaluator_features_only():
    class D:
        keep_eval_features = scalp.Data.keep_eval_features
    d = D()
    d.names = ['other'] + scalp.EVAL_FEATURES
    d.matrix = np.arange(2.0 * len(d.names)).reshape(2, -1).astype(np.float32)
    full = d.matrix.copy()
    rows, sign = [1, 0], np.array([1.0, -1.0])
    want = scalp.eval_rows(d.names, d.matrix, rows, sign, [1, 2], [0.1, 0.2])
    d.keep_eval_features()
    assert d.matrix.shape[1] == len(scalp.EVAL_FEATURES) and np.array_equal(d.matrix, full[:, 1:])
    assert np.array_equal(scalp.eval_rows(d.names, d.matrix, rows, sign, [1, 2], [0.1, 0.2]), want, equal_nan=True)


def test_small_predictions_run_on_one_thread():
    assert train.threads(10) == 1 and train.threads(train.SMALL_PREDICT) == 1
    assert train.threads(train.SMALL_PREDICT + 1) == train.threads()


def test_coin_outside_the_window_lists_is_not_loaded(tmp_path):
    # 30.10: a coin that was in no list during the window gives no rows and its day files are not read at all
    s = Settings(history_days=1, scalp_every_min=1)
    store = BarStore(tmp_path)
    t, x = walk(6 * 1440, seed=3)
    store.write('XUSDT', t, x)
    start, end = int(t[3000]), int(t[6000])
    span, ref = (int(t[0]), end + 3600), dict(btc=None, eth=None)
    reads = []
    store.load = lambda *a: reads.append(a) or BarStore.load(store, *a)
    old = (start // 86400 - 3, start // 86400 - 2)
    assert scalp.coin_rows(('XUSDT', old), store, span, start, end, s, ref) is None and not reads
    inside = (start // 86400 + 1,)
    got = scalp.coin_rows(('XUSDT', inside), store, span, start, end, s, ref)
    assert reads and got is not None and set(got[2] // 86400) == set(inside)


def test_scalp_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(scalp, 'FOLDER', tmp_path / 'models' / 'scalp')
    monkeypatch.setattr(scalp, 'REPORT', tmp_path / 'scalp_training.json')
    monkeypatch.setattr(scalp, 'HISTORY', tmp_path / 'scalp_history.jsonl')
    monkeypatch.setattr(train, 'PROGRESS', tmp_path / 'train_progress.json')
    monkeypatch.setattr(scalp, 'EXIT_DAYS', 3)
    monkeypatch.setattr(scalp, 'EXIT_MIN_TRADES', 300)
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    store = BarStore(tmp_path / 'bars')
    syms = ['BTCUSDT', 'ETHUSDT'] + [f'C{i}USDT' for i in range(6)]
    for k, sym in enumerate(syms):
        t, x = walk(6 * 1440, seed=k + 3)
        x[:, C['spread_bps']] = 2.0
        rng = np.random.default_rng(k)
        for w in ('top5', 'top20', '50', '100'):          # the order book recorded only on the last 2 days
            x[-2 * 1440:, C[f'bid_{w}']] = rng.uniform(1e4, 2e4, 2 * 1440)
            x[-2 * 1440:, C[f'ask_{w}']] = rng.uniform(1e4, 2e4, 2 * 1440)
        store.write(sym, t, x)
    s = Settings(history_days=2, scalp_test_hours=24, scalp_min_pred_pct=-1.0, scalp_days=[1, 2], scalp_book_days=[1, 2],
                 scalp_book_test_hours=12, scalp_book_min_pred_pct=-1.0)
    r = scalp.run(s, store, now=int(t[-1]) + 60, universe=syms)
    assert r.get('error') is None and r['version'] == 'v1' and r['best_test'] in (1, 2)
    assert set(r['variants']) == {1, 2} and r['test_entry']['trades'] > 0
    te = r['test_entry']
    assert te['best_mean'] >= te['mean'] >= te['worst_mean']        # the close lies between the best and the worst point
    assert r['exit_cards']['rows'] > 0 and r['timing']['exit'] >= r['timing']['entry']
    assert r['test_rows'] > 3 * r['test_entry']['decisions'] // 4          # the test decides every minute
    for d in (1, 2):                                   # owner 29.10: every version's test also held by the exit AI
        rows = r['variants'][d]['exit_ai']
        assert [(x['threshold'], x['above']) for x in rows] == [(-1.0, False), (0.0, True)]
        assert all(x['trades'] == 0 or 1 <= x['minutes'] <= scalp.EXIT_MAX_MIN for x in rows)
    assert r['exit_penalty']['held_loss'] == 1.0
    # owner 30.10: the evaluator: the exit AI learns only its own trades, the wider candidates get evaluator cards
    assert r['exit_cards']['candidates'] >= r['exit_cards']['trades'] and r['evaluator']['floor'] == -0.6
    # owner 29.10: the B versions (+ order book) on their own exam (last 12 h here), held by the same exit AI
    assert set(r['book_variants']) == {1, 2} and r['book_since'] >= int(t[-1]) - 2 * 86400
    for d in (1, 2):
        b = r['book_variants'][d]
        assert b['decisions'] < r['variants'][d]['decisions'] and b['live_features'] > 0 and 0 < b['book_days'] <= 1.5
        assert [(x['threshold'], x['above']) for x in b['exit_ai']] == [(-1.0, False)]
    m = scalp.load()
    assert set(m['entries']) == {1, 2} and set(m['meta']['entries']) == {1, 2}
    assert set(m['book']) == {1, 2} and any(n.startswith('book_') for n in m['meta']['book_entries'][2])
    # owner 29.10 21:37 PC: the ordinary versions and the exit AI learn the order book too (scalp_live_min_finite)
    assert all(any(n.startswith('book_') for n in m['meta']['entries'][d]) for d in (1, 2))
    assert any(n.startswith('book_') for n in m['meta']['exit_names'])
    assert m['exit'] is not None and m['meta']['exit_names'][-len(scalp.EXIT_STATE):] == scalp.EXIT_STATE
    assert json.loads(scalp.REPORT.read_text(encoding='utf8'))['model'] == m['id']
    assert m['eval'] is not None and r['evaluator']['cards'] >= scalp.EVAL_MIN_CARDS and r['evaluator']['gate_labels']
    # owner 30.10 (16:20 PC): the cards come from every version's own predictions, the evaluator knows the version
    assert set(r['exit_cards']['versions']) == {1, 2} and m['meta']['eval_names'] == scalp.EVAL_NAMES
    assert r['evaluator']['check_cards'] >= scalp.EVAL_MIN_CARDS // 2       # the separate marking before the check
    # owner 29.10: the exit champion: first run has none, its checking model is saved for the next run
    assert r['exit_champion']['kept'] is False and m['exit_check'] is not None and m['meta']['exit_check_names']
    # owner 29.10: the champion rule. First run: no champion, the new models win and keep their checking models
    assert all(r['champion'][d]['kept'] is False and r['champion'][d]['model'] == m['id'] for d in (1, 2))
    assert set(m['meta']['check_entries']) == {'1', '2'} and set(scalp.champions()) == {1, 2}
    first = {d: (scalp.FOLDER / m['id'] / f'entry_d{d}.txt').read_text() for d in (1, 2)}
    # a margin no new model can beat: every version keeps its champion, its models are copied into the new folder
    r2 = scalp.run(s.model_copy(update=dict(scalp_champion_margin_pct=100.0)), store, now=int(t[-1]) + 60, universe=syms)
    assert r2['version'] == 'v2'
    m2 = scalp.load()
    for d in (1, 2):
        c = r2['champion'][d]
        assert c['kept'] and c['model'] == m['id'] and c['version'] == 'v1' and c['old'] is not None
        assert r2['variants'][d]['champion']['kept']          # c['old'] counts the held trades, the row the 15-minute ones
        assert (scalp.FOLDER / m2['id'] / f'entry_d{d}.txt').read_text() == first[d]
        assert (scalp.FOLDER / m2['id'] / f'entry_check_d{d}.txt').exists()
    assert {d: c['version'] for d, c in scalp.champions().items()} == {1: 'v1', 2: 'v1'}
    # the exit AI under the same margin: the working one stays, copied with its checking model into v2
    ch = r2['exit_champion']
    assert ch['kept'] and ch['min_trades'] == 5 and ch['from'] == m['id'] and ch['version'] == 'v1'
    assert m2['meta']['exit_from'] == m['id'] and m2['meta']['exit_names'] == m['meta']['exit_names']
    assert m2['exit'].model_to_string() == m['exit'].model_to_string() and m2['exit_check'] is not None
    if ch['new'].get('trades'):                     # the check rows show the exit AI that trades
        assert r2['test_exit'] == ch['old']
    assert 'остался от v1' in r2['result']
    # the rule off: every training replaces the models again
    r3 = scalp.run(s.model_copy(update=dict(scalp_champion=False)), store, now=int(t[-1]) + 60, universe=syms)
    assert r3['version'] == 'v3' and r3['champion'] == {}
    assert r3['exit_champion']['kept'] is False and 'exit_from' not in scalp.load()['meta']


def test_exit_check_takes_every_versions_trades_once():
    # owner 29.10: the exit AI is checked on the test trades of all versions (best version alone had 1 trade)
    tr = lambda rows, pred: dict(row=np.array(rows), side=np.ones(len(rows)), pred=np.array(pred, float))
    checks = {7: ({}, tr([5, 9, 2], [0.1, 0.2, 0.3]), None), 14: ({}, tr([9, 4], [0.5, 0.6]), None),
              30: ({}, tr([], []), None)}
    got = scalp.check_trades(checks)
    assert sorted(got['row']) == [2, 4, 5, 9] and len(got['pred']) == 4
    assert got['pred'][list(got['row']).index(9)] == 0.2                      # the first version's copy of row 9
    assert len(scalp.check_trades({30: ({}, tr([], []), None)})['row']) == 0


def test_exit_champion_rule_owner_29_10(monkeypatch):
    # the fresh exit AI replaces the working one only when better by 0.1 % per trade on >= 5 check trades per day
    s = Settings(scalp_test_hours=48)
    champ = dict(id='old', version='v7', exit=Const(0.0), exit_check=Const(0.0), meta=dict(exit_check_names=['a']))
    old = dict(trades=30, ai=0.20)
    monkeypatch.setattr(scalp, 'exit_check', lambda cards, booster, names, **kw: dict(old))
    new = lambda ai, n=30: dict(trades=n, ai=ai)
    got = scalp.exit_champion({}, new(0.29), champ, s)
    assert got['kept'] and got['min_trades'] == 10 and got['old'] == old and got['version'] == 'v7'
    assert not scalp.exit_champion({}, new(0.30), champ, s)['kept']
    assert scalp.exit_champion({}, new(5.0, 9), champ, s)['kept']                 # 9 trades < 10: stays
    assert not scalp.exit_champion({}, new(5.0, 10), champ, s)['kept']
    assert not scalp.exit_champion({}, new(-1.0), None, s)['kept']               # no working exit AI yet
    assert not scalp.exit_champion({}, new(-1.0), dict(champ, exit_check=None), s)['kept']   # trained before the rule
    assert scalp.exit_champion(None, None, champ, s)['kept']                     # no check this time: stays
    champ['meta']['exit_from'], champ['meta']['exit_version'] = 'older', 'v3'      # a champion kept before keeps its origin
    assert scalp.exit_champion({}, new(0.0), champ, s)['version'] == 'v3'
    monkeypatch.setattr(scalp, 'exit_check', lambda cards, booster, names, **kw: dict(trades=0))
    assert not scalp.exit_champion({}, new(-1.0), champ, s)['kept']             # it cannot score (features gone)


def test_champion_pick():
    s = Settings(scalp_champion_entry_min_per_day=5, scalp_champion_margin_pct=0.1, scalp_champion_k_minus_max=None,
                 scalp_champion_k_plus_min=None, scalp_champion_k_relative=False,
                 scalp_champion_entry_rule='full')
    pick = lambda new, old: scalp.champion_pick(new, old, s, 48)[0]
    assert pick(dict(trades=3, mean=1.0), None) is False                    # no champion: the new model
    assert pick(dict(trades=9, mean=2.0), dict(trades=50, mean=0.0))        # 9 < 5 a day x 2 days: the old stays
    assert pick(dict(trades=10, mean=0.25), dict(trades=40, mean=0.2))      # better, but not by 0.1
    assert pick(dict(trades=10, mean=0.3), dict(trades=40, mean=0.2)) is False
    assert pick(dict(trades=12, mean=0.05), dict(trades=4, mean=3.0))       # a champion below 10 trades counts 0 %
    assert pick(dict(trades=12, mean=0.1), dict(trades=4, mean=3.0)) is False
    assert pick(dict(trades=12, mean=-0.5), dict(trades=0, mean=None))      # a losing new model does not replace silence
    assert Settings().scalp_champion and Settings().scalp_champion_min_per_day == 5.0


def test_champion_k_relative_owner_29_10_0022():
    # owner 29.10 00:22 PC: K+ above the working model's, K- not above it (bars off by default); the 'full' rule since 30.10
    s = Settings(scalp_champion_entry_rule='full')
    assert s.scalp_champion_k_relative and s.scalp_champion_k_minus_max is None and s.scalp_champion_k_plus_min is None
    old = dict(trades=40, mean=0.0, k_minus=0.31, k_plus=0.20)
    pick = lambda **kw: scalp.champion_pick(dict(dict(trades=20, mean=0.2, k_minus=0.31, k_plus=0.21), **kw), old, s, 48)[0]
    assert pick() is False                                                    # K+ 0.20 -> 0.21, K- equal: the new one
    assert pick(k_plus=0.20)                                                  # K+ not higher
    assert pick(k_minus=0.32)                                                 # K- worse
    assert pick(mean=0.05)                                                    # K better, money not
    assert pick(trades=19)
    assert scalp.champion_pick(dict(trades=20, mean=0.2, k_minus=0.9, k_plus=0.1), dict(old, trades=5), s, 48)[0] is False
    assert scalp.champion_pick(dict(trades=20, mean=0.2, k_minus=0.9, k_plus=0.1), None, s, 48)[0] is False


def test_champion_k_plus_only_owner_30_10():
    """Owner 30.10 (02:05 PC, audit C-2): a new entry model replaces the working one with 20+ trades in 48 h and a mean
    K+ at least 0.01 above it; the money margin and K- are not asked any more; a working model below 20 trades is none."""
    s = Settings(scalp_champion_entry_rule='k_plus')
    assert s.scalp_champion_entry_rule == 'k_plus' and s.scalp_champion_k_plus_step == 0.01
    old = dict(trades=65, mean=0.12, k_minus=0.30, k_plus=0.20)
    pick = lambda **kw: scalp.champion_pick(dict(dict(trades=20, mean=-0.5, k_minus=0.9, k_plus=0.21), **kw), old, s, 48)[0]
    assert pick() is False                                    # K+ 0.20 -> 0.21: the new one, money and K- not asked
    assert pick(k_plus=0.209)                                 # not 0.01 higher
    assert pick(k_plus=None)
    assert pick(trades=19)                                    # 19 < 20 a 48 h test
    assert scalp.champion_pick(dict(trades=20, mean=0.0, k_plus=0.1), dict(old, trades=5), s, 48)[0] is False
    assert scalp.champion_pick(dict(trades=3, k_plus=0.1, mean=0.0), None, s, 48)[0] is False   # no champion
    # the run (v69 14 days, 30.10): +0.06 vs -0.50 % but K+ 0.153 < 0.170 -> stays; v67 14 days K+ 0.257 vs 0.169 -> new
    assert scalp.champion_pick(dict(trades=25, mean=0.06, k_plus=0.153), dict(trades=31, k_plus=0.17, mean=-0.5), s, 48)[0]
    assert scalp.champion_pick(dict(trades=40, mean=0.81, k_plus=0.257), dict(trades=32, k_plus=0.169, mean=-0.47), s, 48)[0] is False


def test_minute_candles_out_owner_30_10(monkeypatch):
    """Owner 30.10: no model learns the 1-minute candles; a working model that still uses them counts as none once the
    new one has its check trades (scalp_champion_replace_minute), entry and exit."""
    assert train.minute_bar('m1_atr_14') and train.minute_bar('rv_1440') and train.minute_bar('btc_rv_60')
    assert not any(train.minute_bar(n) for n in ('m5_atr_14', 'm15_ret_1', 'm240_rsi_14', 'ret_1440', 'lv_range60_atr',
                                                 'btc_ret_5', 'xs_5_breadth', 'book_imb_top20', 'm5_form_ret'))
    names = ['m1_ret_1', 'm1_atr_14', 'm5_ret_1', 'm15_atr_14', 'rv_1440', 'day_ret']
    use = train.select(names, np.ones((10, len(names)), np.float32), np.random.default_rng(0))
    assert use == ['m5_ret_1', 'm15_atr_14', 'day_ret']
    s = Settings(scalp_champion_entry_rule='k_plus')
    assert s.scalp_champion_replace_minute
    old = dict(trades=65, mean=0.12, k_plus=0.50)
    new = dict(trades=20, mean=-0.1, k_plus=0.21)
    assert scalp.champion_pick(new, old, s, 48)[0]                                   # K+ lower: old stays...
    assert scalp.champion_pick(new, old, s, 48, minute=True)[0] is False            # ...unless it uses 1m candles
    assert scalp.champion_pick(dict(new, trades=19), old, s, 48, minute=True)[0]    # still 20 trades needed
    champ = dict(id='old', version='v7', exit=Const(0.0), exit_check=Const(0.0), meta=dict(exit_check_names=['m1_ret_1']))
    monkeypatch.setattr(scalp, 'exit_check', lambda cards, booster, names, **kw: dict(trades=30, ai=0.50))
    assert not scalp.exit_champion({}, dict(trades=30, ai=0.0), champ, s)['kept']   # 1m champion: the new one
    assert scalp.exit_champion({}, dict(trades=9, ai=0.0), champ, s)['kept']        # 9 < 10 trades: stays
    off = Settings(scalp_champion_replace_minute=False)
    assert scalp.exit_champion({}, dict(trades=30, ai=0.0), champ, off)['kept']
    champ['meta']['exit_check_names'] = ['m5_ret_1']
    assert scalp.exit_champion({}, dict(trades=30, ai=0.0), champ, s)['kept']       # no 1m: the usual +0.1 % rule


def test_champion_k_bars_owner_29_10_2309():
    # owner 29.10 23:09 PC: entry needs 10 trades a day (20 in 48 h), mean K- <= 0.3 and K+ >= 0.9, hard bars (now off
    # by default, owner 00:22 PC; still settable)
    s = Settings(scalp_champion_k_minus_max=0.3, scalp_champion_k_plus_min=0.9, scalp_champion_k_relative=False,
                 scalp_champion_entry_rule='full')
    assert s.scalp_champion_entry_min_per_day == 10.0
    assert s.scalp_champion_min_per_day == 5.0 and not hasattr(s, 'scalp_train_retry_s')       # the exit AI keeps 5 a day
    pick = lambda new, old=dict(trades=40, mean=0.0): scalp.champion_pick(new, old, s, 48)[0]
    good = dict(trades=20, mean=0.2, k_minus=0.3, k_plus=0.9)
    assert pick(good) is False
    assert pick(dict(good, trades=19))                                       # 19 < 20
    assert pick(dict(good, k_minus=0.31))                                    # K- above the bar
    assert pick(dict(good, k_plus=0.89))                                     # K+ below the bar
    assert pick(dict(good, k_plus=None))
    assert pick(dict(good, mean=0.05))                                       # bars passed, money not
    assert pick(dict(good, k_minus=0.9), None) is False                      # no champion: the new model
    assert 'K−' in scalp.champion_pick(dict(good, k_minus=0.5), dict(trades=1), s, 48)[1]
    # K- / K+: % of the price after costs in, costs added back; a stopped trade's worst = its stop -> K- 1
    c = s.round_trip_cost() * 100
    km, kp = scalp.k_coefs(np.array([2 - c, 8 - c]), np.array([-1 - c, -5 - c]), np.array([2.0, 4.0]), s)
    assert km == round((0.5 + 1.0) / 2, 3) and kp == round((0.5 + 1.0) / 2, 3)
    km, kp = scalp.k_coefs(np.array([-c - 0.1]), np.array([0.5 - c]), np.array([2.0]), s)
    assert (km, kp) == (0.0, 0.0)                                             # never against / never our way


def test_paper_accounts_per_version_and_wick_stop(tmp_path):
    from backend.vivaly.paper import Paper, Store
    s = Settings(scalp_book_min_pred_pct=-0.2, scalp_eval=False)
    p = Paper(Store(tmp_path / 'v.sqlite'), s)
    assert {'S7', 'S14', 'S30', 'F7', 'F14', 'F30', 'B7', 'B14'} <= set(p.accounts) and 'B30' not in p.accounts
    assert s.min_listing_days == 30 and s.scalp_test_hours == 48 and s.scalp_book_test_hours == 24
    assert (p.accounts['B7'].margin, p.accounts['B7'].max_positions) == (50, 10)
    # owner 29.10 21:37 PC: B7 / B14 off by default; an account that still holds a trade keeps it until it closes
    assert Settings().scalp_book_min_pred_pct is None and 'B7' not in Paper(Store(tmp_path / 'w.sqlite'), Settings()).accounts
    old = Paper(Store(tmp_path / 'b.sqlite'), s)
    old.positions['B7']['QUSDT'] = dict(side='LONG')
    old.save()
    left = Paper(Store(tmp_path / 'b.sqlite'), Settings())
    assert 'B7' in left.accounts and 'B14' not in left.accounts and left.accounts['B7'].margin == 50
    acc = p.accounts['S7']
    assert (acc.margin, acc.leverage, acc.max_positions) == (50, 5, 10)          # owner 28.10: 10 x 50 USDT, 5x
    assert (p.accounts['F14'].margin, p.accounts['F14'].max_positions) == (50, 10)
    pos = p.open('S7', 'XUSDT', 'LONG', 100.0, 100.0, 2.0, 1000.0, dict(target='scalp15'))
    assert np.isclose(pos['be_trigger'], pos['entry'] * 1.01)   # owner 11.11 (#337): stop 2 % is near -> break-even at half the way, +1 %
    assert not p.bar('XUSDT', 960, 100, 100, 97, 1001)   # the minute began before the entry: its wick is older
    closed = p.bar('XUSDT', 1020, 100, 100.2, 97.5, 1081)  # quotes kept coming, the wick still hits the stop
    assert closed and closed[0]['reason'] == 'STOP' and np.isclose(closed[0]['exit'], pos['stop'] * (1 - s.slippage))


@pytest.mark.new_defaults
def test_real_has_no_coin_pause_owner_1_11():
    from backend.vivaly import real
    assert real.PAUSE_AFTER_LOSS_S == real.PAUSE_AFTER_CLOSE_S == 0      # owner 1.11: no pause at all (was 15 min)


@pytest.mark.new_defaults
def test_owner_1_11_defaults_one_version_one_trade_reinvest(tmp_path):
    """Owner 1.11 plan: one version (7 days), paper = one trade on the whole account, 100 USDT, 10x, profit reinvested,
    no coin pause, exit evaluator off, 60 minutes at most, candidates from -0.7."""
    from backend.vivaly.paper import Paper, Store
    s = Settings()
    assert s.scalp_days == [7] and s.scalp_real_entry_days == 7 and s.pause_after_close_s == 0
    assert (s.scalp_positions, s.scalp_leverage, s.scalp_deposit_share, s.scalp_reinvest) == (1, 10, 1.0, True)
    assert s.scalp_exit_eval is False and s.scalp_time_limit_min == 60 and s.scalp_eval_floor_pct == -0.7
    names = [a.name for a in s.scalp_accounts()]
    assert 'O7' in names and not any(n.endswith(('14', '30')) for n in names if n[0] in 'OP')
    paper = Paper(Store(tmp_path / 'p.sqlite'), s)
    acc = next(a for a in s.scalp_accounts() if a.name == "O7")
    assert paper.reinvest_since and paper.margin('O7') == acc.margin
    since = paper.reinvest_since
    assert Paper(Store(tmp_path / 'p.sqlite'), s).reinvest_since == since      # kept across restarts


def scalp_engine(tmp_path, s, model):
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    from backend.vivaly.paper import Paper, Store
    paper = Paper(Store(tmp_path / 'p.sqlite'), s)
    e = Engine.__new__(Engine)
    e.paper, e.store, e.pool, e.settings = paper, paper.store, None, s
    e.real = SimpleNamespace(armed=False, state=dict(positions={}), client=None, entry_days=0)
    e.scalp_now, e.scalp_history, e.scalp_pick, e.errors = None, [], None, {}
    e.model = model
    e.load_model = lambda: None
    e.round_log = lambda row: None
    return e


class Entry:              # columns: f1, side, stop -> f1 * side * scale
    def __init__(self, scale=1.0):
        self.scale = scale

    def predict(self, x, num_threads=1):
        return x[:, 0] * x[:, 1] * self.scale


def test_engine_scalp_round_and_exit(tmp_path):
    """Entry round: every version on its own paper account, best side per coin from +0.5 %, one trade per coin, the
    best prediction kept for the panel; exit: the exit AI closes below 0, minute 60 closes anyway, old goals' trades
    are retired."""
    import asyncio
    from types import SimpleNamespace

    class Exit:
        def __init__(self):
            self.value = 0.2

        def predict(self, x, num_threads=1):
            return np.full(len(x), self.value)

    s = Settings(scalp_min_pred_pct=0.5, scalp_real_versions='best', scalp_eval=False)   # the round logic, old +0.5 threshold and pick
    t0 = 1_790_000_040
    names = ['f1', 'm15_atr_14']
    matrix = np.array([[0.9, 0.005], [-0.7, 0.005], [0.2, 0.005], [0.8, np.nan]], np.float32)
    coins = ['AUSDT', 'BUSDT', 'CUSDT', 'DUSDT']
    quotes = {c: dict(bid=10.0, ask=10.01, t=t0) for c in coins}
    ex = Exit()
    entry_names = ['f1', 'side', 'stop_pct']
    e = scalp_engine(tmp_path, s, dict(id='m1', version='v1', entries={7: Entry(), 14: Entry(0.6), 30: Entry(0.1)}, exit=ex,
                                       meta=dict(entries={7: entry_names, 14: entry_names, 30: entry_names},
                                                 variants={'7': dict(total=-1.0, top100=0.1), '14': dict(total=2.0, top100=0.0),
                                                           '30': dict(skipped='100 строк')},
                                                 exit_names=['f1'] + scalp.EXIT_STATE)))
    now = [t0]
    e.feed = SimpleNamespace(now=lambda: now[0], quotes=quotes)
    paper = e.paper
    e.market_row = lambda sym: (names, matrix[coins.index(sym)], 10.0, now[0])
    e.rings = {c: None for c in coins}
    asyncio.run(e.enter_scalp(t0, t0, coins, names, matrix, {}, []))
    book = paper.positions['S7']
    assert set(book) == {'AUSDT', 'BUSDT'} and book['AUSDT']['side'] == 'LONG' and book['BUSDT']['side'] == 'SHORT'
    assert book['AUSDT']['stop_pct'] == 1.0 and book['AUSDT']['decision']['target'] == scalp.TARGET
    assert set(paper.positions['S14']) == {'AUSDT'} and not paper.positions['S30']     # 0.54 / 0.42 and 0.09
    assert book['AUSDT']['decision']['days'] == 7 and paper.positions['S14']['AUSDT']['decision']['days'] == 14
    # F7 / F14 / F30: every version without the threshold, any prediction above 0 (30 days: 0.09, 0.07, 0.02)
    for d in (7, 14, 30):
        assert set(paper.positions[f'F{d}']) == {'AUSDT', 'BUSDT', 'CUSDT'}
        assert {p['decision']['days'] for p in paper.positions[f'F{d}'].values()} == {d}
    assert paper.positions['F14']['AUSDT']['decision'] is not paper.positions['S14']['AUSDT']['decision']
    # no paper trades yet: real follows the best on the history check (14 days), the panel shows its predictions
    assert e.scalp_pick['days'] == 14 and e.scalp_now['real_days'] == 14
    assert np.isclose(e.scalp_now['best'], 0.54) and e.scalp_now['above'] == 1 and np.isclose(e.scalp_now['best_any'], 0.9)
    assert e.scalp_now['versions']['7']['above'] == 2 and e.last_round['candidates'][0]['symbol'] == 'AUSDT'
    # owner 31.10: the chart row keeps the round's entries, one per coin on the deciding S accounts, and real's
    assert sorted(e.scalp_history[-1][3]) == [['AUSDT', 'L'], ['BUSDT', 'S']] and e.scalp_history[-1][4] == []
    paper.positions['A']['ZUSDT'] = dict(book['AUSDT'], symbol='ZUSDT', account='A', decision=dict(target='goal'))
    assert e.from_old_model(paper.positions['A']['ZUSDT']) and not e.from_old_model(book['AUSDT'])
    del paper.positions['A']['ZUSDT']
    # owner 29.10: a new version keeps the trades of the previous one; the working exit AI manages them (below)
    book['AUSDT']['decision'].update(model='m0', version='v0')
    assert not e.from_old_model(book['AUSDT']) and asyncio.run(e.retire_old_trades()) == []
    assert Settings().scalp_train_every_s == 3600          # owner 29.10 21:37 PC: every hour
    now[0] = t0 + 120
    for q in quotes.values():
        q['t'] = now[0]
    del e.rings['BUSDT']                                 # after a restart B's history is not loaded yet: B waits
    asyncio.run(e.exits(t0 + 120))                       # holding pays: kept
    assert set(book) == {'AUSDT', 'BUSDT'} and book['AUSDT']['exit_ai_pct'] == 0.2 and 'exit_ai_pct' not in book['BUSDT']
    e.rings['BUSDT'] = None
    paper.positions['F7']['CUSDT']['decision']['t'] = t0 + 120 - 240 * 60     # owner 31.10: minute 240, the exit AI holds: closed
    asyncio.run(e.exits(t0 + 120))
    assert {t['symbol']: t['reason'] for t in paper.store.trades('F7')} == {'CUSDT': 'TIME_240'}
    assert Settings().scalp_time_limit_min == 240
    assert Settings().scalp_decision_every_s == 300      # owner 31.10: the entry round on closed 5-minute candles
    ex.value = -0.1
    book['BUSDT']['decision']['t'] = t0 - 3780          # owner 30.10: 65 minutes old closes by the exit AI only, no time limit
    asyncio.run(e.exits(t0 + 120))
    closed = {t['symbol']: t['reason'] for t in paper.store.trades('S7')}
    # owner 29.10: the exit AI may close from minute 5 only: A (minute 2, below 0) is kept, its prediction shown
    assert set(book) == {'AUSDT'} and book['AUSDT']['exit_ai_pct'] == -0.1 and closed == {'BUSDT': 'AI_EXIT'}
    now[0] = t0 + 300
    for q in quotes.values():
        q['t'] = now[0]
    asyncio.run(e.exits(t0 + 300))
    closed = {t['symbol']: t['reason'] for t in paper.store.trades('S7')}
    assert not book and closed == {'AUSDT': 'AI_EXIT', 'BUSDT': 'AI_EXIT'}
    assert not paper.positions['S14']


def test_real_follows_the_best_version_on_paper(tmp_path):
    """Owner 28.10: % of deposit since the launch (later the last 3 days); with 30 trades only those versions compete
    and real changes only for a lead of at least 1 % of deposit ('best'; since 29.10 the owner fixes version 7)."""
    s = Settings(scalp_real_versions='best')
    names = ['f1', 'side', 'stop_pct']
    e = scalp_engine(tmp_path, s, dict(id='m1', version='v1', entries={7: Entry(), 14: Entry(), 30: Entry()}, exit=None,
                                       meta=dict(entries={7: names, 14: names, 30: names},
                                                 variants={'30': dict(total=1.0, top100=0.2)})))
    t0 = 1_790_000_000
    assert e.real_version(t0)['days'] == 30                                     # the history check

    def trades(account, n, pnl, t):
        for k in range(n):
            e.store.add_trade(dict(account=account, symbol='X', opened=t, closed=t + k, pnl=pnl))
    trades('F14', 40, 5.0, t0 + 30)                       # the account without the threshold never steers real
    trades('S7', 2, 2.5, t0 + 60)                       # +5 USDT = +1 % of the 500 USDT paper deposit
    assert e.real_version(t0 + 3600)['days'] == 7 and 'нет 30 сделок' in e.scalp_pick['why']
    trades('S14', 30, 0.5, t0 + 120)                    # +3 %, 30 trades: only S14 competes now
    assert e.real_version(t0 + 7200)['days'] == 14
    trades('S30', 30, 0.6, t0 + 180)                   # +3.6 %: ahead by 0.6 % < 1 %, real stays on 14
    assert e.real_version(t0 + 7300)['days'] == 14 and 'остаёмся' in e.scalp_pick['why']
    trades('S30', 5, 0.5, t0 + 240)                     # +4.1 %: ahead by 1.1 %
    assert e.real_version(t0 + 7400)['days'] == 30
    assert e.store.get('scalp_real_version')['days'] == 30
    # after 3 days only the last 72 h count: the old trades drop out, nobody has 30 trades -> best % of the window
    trades('S7', 1, 1.5, t0 + 80 * 3600)
    assert e.real_version(t0 + 80 * 3600 + 60)['days'] == 7
    e.settings = Settings(scalp_real_versions='fixed', scalp_real_days=30)
    assert e.real_version(t0 + 80 * 3600 + 120)['days'] == 30 and 'выбор владельца' in e.scalp_pick['why']


def test_real_takes_every_version_above_zero_once_per_coin(tmp_path):
    """Owner 28.10: real enters on the signals of all versions above 0 (no +0.5 % threshold); a coin wanted by several
    versions goes once, with the higher prediction; 'best' keeps the old scheme (the picked version from +0.5 %)."""
    import asyncio
    from types import SimpleNamespace

    class Real:
        armed, client, entry_days = True, object(), 0

        def __init__(self):
            self.state, self.got = dict(positions={}), []

        def free_slots(self):
            return 5 - len(self.got)

        async def enter(self, sym, side, stop_pct, decision):
            self.got.append((sym, side, decision['days'], round(decision['expected_pct'], 2)))
            return True

    names = ['f1', 'm15_atr_14']
    matrix = np.array([[0.9, 0.005], [-0.3, 0.005], [0.05, 0.005]], np.float32)
    coins = ['AUSDT', 'BUSDT', 'CUSDT']
    entry_names = ['f1', 'side', 'stop_pct']
    t0 = 1_790_000_040
    for mode, want in (('all', [('AUSDT', 'LONG', 7, 0.9), ('BUSDT', 'SHORT', 7, 0.3), ('CUSDT', 'LONG', 7, 0.05)]),
                       ('best', [('AUSDT', 'LONG', 14, 0.54)]),
                       ('fixed', [('AUSDT', 'LONG', 7, 0.9), ('BUSDT', 'SHORT', 7, 0.3)]),
                       ('mean', [('AUSDT', 'LONG', 14, 0.54), ('BUSDT', 'SHORT', 14, 0.18), ('CUSDT', 'LONG', 14, 0.03)])):
        # owner 29.10 17:52 PC 'mean': version 14 has more % per trade with the exit AI above 0, every signal above 0
        # owner 29.10 'fixed': only version scalp_real_days, from its own threshold (here 0.1: CUSDT 0.05 stays out)
        s = Settings(scalp_ai=True, scalp_real_versions=mode, scalp_min_pred_pct=0.5, scalp_real_days=7,
                     scalp_real_min_pred_pct=0.1 if mode == 'fixed' else 0.0)
        held = lambda mean: [dict(threshold=-0.2, above=False, trades=5, mean=1.0), dict(threshold=0.0, above=True, trades=12, mean=mean)]
        (tmp_path / mode).mkdir()
        e = scalp_engine(tmp_path / mode, s, dict(id='m1', version='v1', entries={7: Entry(), 14: Entry(0.6)}, exit=None,
                                                  meta=dict(entries={7: entry_names, 14: entry_names},
                                                            variants={'7': dict(total=-1.0, exit_ai=held(-0.1)),
                                                                      '14': dict(total=2.0, exit_ai=held(0.3))})))
        e.real = Real()
        e.feed = SimpleNamespace(now=lambda: t0, quotes={c: dict(bid=10.0, ask=10.01, t=t0) for c in coins})
        asyncio.run(e.enter_scalp(t0, t0, coins, names, matrix, {}, []))
        assert e.real.got == want, mode
        # owner 30.10: the panel's button: real takes that version only, whatever the mode picked
        e.real = Real()
        e.real.entry_days = 14
        asyncio.run(e.enter_scalp(t0, t0, coins, names, matrix, {}, []))
        assert {g[2] for g in e.real.got} <= {14} and e.scalp_pick['days'] == 14 and e.scalp_pick['only'] == 14, mode
        assert e.scalp_now['real_days'] == 14 and 'выбор владельца' in e.scalp_pick['why']
        e.real = Real()
        e.real.entry_days = 30                                 # a version the model does not have: no real entries
        asyncio.run(e.enter_scalp(t0, t0, coins, names, matrix, {}, []))
        assert e.real.got == [], mode


def test_scalp_threshold_owner_29_10():
    """Owner 29.10: S7 / S14 / S30 enter from -0.2 (year walk-forward), F stays above 0; real takes only version 7
    from -0.2 (owner 29.10 11:34 PC)."""
    s = Settings()
    assert s.scalp_min_pred_pct == -0.2 and s.scalp_free_min_pred_pct == 0.0 and s.scalp_real_min_pred_pct == 0.0
    assert s.scalp_real_versions == 'eval' and s.scalp_real_pick_days == [7, 14]
    assert s.scalp_real_entry_days == 30                  # owner 30.10: real starts on the 30 days version


def test_real_picks_7_or_14_by_mean_with_exit_ai(tmp_path):
    """Owner 29.10 17:52 PC: real takes 7 or 14 days, whichever has more net % per trade on the 48 h check held by the
    exit AI above 0 (the row above=True, not the S one); 30 never; no trades / a tie keeps the current pick."""
    names = ['f1', 'side', 'stop_pct']
    row = lambda s_mean, f_mean, f_trades=10: dict(total=0.0, exit_ai=[dict(threshold=-0.2, above=False, trades=10, mean=s_mean),
                                                                    dict(threshold=0.0, above=True, trades=f_trades, mean=f_mean)])
    model = dict(id='m1', version='v1', entries={7: Entry(), 14: Entry(), 30: Entry()}, exit=None,
                 meta=dict(entries={7: names, 14: names, 30: names},
                           variants={'7': row(0.1, 0.2), '14': row(2.0, 0.35), '30': row(5.0, 9.0)}))
    e = scalp_engine(tmp_path, Settings(scalp_real_versions='mean'), model)
    t0 = 1_790_000_000
    assert e.real_version(t0)['days'] == 14 and '14 дн. +0.35 %' in e.scalp_pick['why']
    assert e.store.get('scalp_real_version')['days'] == 14
    model['meta']['variants'] = {'7': row(0.1, 0.5), '14': row(0.1, 0.35)}         # the next training: 7 leads
    assert e.real_version(t0 + 7200)['days'] == 7
    model['meta']['variants'] = {'7': row(0.1, 0.3), '14': row(0.1, 0.3)}          # a tie: stays on 7
    assert e.real_version(t0 + 14400)['days'] == 7
    model['meta']['variants'] = {'7': row(0.1, None, 0), '14': row(0.1, -0.4)}     # 7 has no trades: 14 even below 0
    assert e.real_version(t0 + 21600)['days'] == 14
    model['meta']['variants'] = {'7': dict(total=0.0), '14': dict(skipped='10 строк')}  # no exit AI check: keep
    assert e.real_version(t0 + 28800)['days'] == 14 and 'остаётся прежняя' in e.scalp_pick['why']


def test_real_pick_needs_min_trades_owner_30_10(tmp_path):
    """Owner 30.10 (audit C-1): a version competes for real only with Settings.scalp_real_pick_min_trades (10) trades on
    the exit AI check above 0; 4 trades at +1.52 % no longer beat 20 trades at +0.41 %."""
    names = ['f1', 'side', 'stop_pct']
    row = lambda mean, trades: dict(total=0.0, exit_ai=[dict(threshold=0.0, above=True, trades=trades, mean=mean)])
    model = dict(id='m1', version='v1', entries={7: Entry(), 14: Entry()}, exit=None,
                 meta=dict(entries={7: names, 14: names}, variants={'7': row(0.41, 20), '14': row(1.52, 4)}))
    e = scalp_engine(tmp_path, Settings(scalp_real_versions='mean'), model)
    assert Settings(scalp_real_versions='mean').scalp_real_pick_min_trades == 10
    t0 = 1_790_000_000
    assert e.real_version(t0)['days'] == 7 and '14 дн. 4 сд.' in e.scalp_pick['why']
    model['meta']['variants'] = {'7': row(0.41, 9), '14': row(1.52, 4)}             # nobody has 10: keep the current
    assert e.real_version(t0 + 3600)['days'] == 7 and 'остаётся прежняя' in e.scalp_pick['why']
    model['meta']['variants'] = {'7': row(0.41, 20), '14': row(0.6, 10)}            # exactly 10 competes
    assert e.real_version(t0 + 7200)['days'] == 14

@pytest.mark.new_defaults   # the spike is a rule of the 1.11 plan era (the old labels knew none)
def test_spike_close_owner_31_10(tmp_path):
    """Owner 31.10: +0.5 of the stop within 5 minutes and above 0 after costs closes the trade, LONG and SHORT."""
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    s = Settings()
    assert (s.scalp_spike_stop, s.scalp_spike_min) == (0.5, 5)
    e = SimpleNamespace(settings=s)
    close = lambda p, age, mid, d=1: Engine.spike_close(e, p, age, mid, 100.0, d)
    p = dict(stop_pct=2.0)                                    # 0.5 of the stop = 1 % of the price
    assert [close(p, a, 100.0) for a in range(1, 7)] == [False] * 6
    assert close(p, 7, 100.99) is False and close(p, 8, 101.0) is True    # 0.99 %, then 1 % in 5 minutes
    assert len(p['mids']) <= 7
    p = dict(stop_pct=2.0)                                    # the jump is there, the trade is below 0 after 0.21 % costs
    close(p, 1, 99.1)
    assert close(p, 6, 100.1) is False
    p = dict(stop_pct=2.0)                                    # SHORT: the price falls; next minute no move: no close
    close(p, 1, 100.0, d=-1)
    assert close(p, 6, 99.0, d=-1) is True and close(p, 7, 99.0, d=-1) is False
    p = dict(stop_pct=2.0)                                    # the move against us is no spike
    close(p, 1, 100.0)
    assert close(p, 6, 98.0) is False
    p = dict(stop_pct=2.0)                                    # no mid exactly 5 minutes ago (a round was skipped)
    close(p, 2, 100.0)
    assert close(p, 6, 102.0) is False
    p = dict(stop_pct=2.0)                                    # the same minute twice keeps one mid
    close(p, 1, 100.0), close(p, 1, 100.5)
    assert p['mids'] == [[1, 100.5]]
    close(p, 2, 100.0)
    e.settings = Settings(scalp_spike_stop=None)              # switched off
    assert close(p, 6, 105.0) is False


def test_spike_closes_paper_and_real_owner_31_10(tmp_path):
    """The exit round: the exit AI says hold, the spike closes the paper trade and asks real to close, reason SPIKE."""
    import asyncio
    from types import SimpleNamespace

    class Exit:
        def predict(self, x, num_threads=1):
            return np.full(len(x), 0.3)

    t0 = 1_790_000_040
    e = scalp_engine(tmp_path, Settings(scalp_spike_stop=0.5), dict(id='m1', version='v1', entries={7: Entry()}, exit=Exit(),
                                                meta=dict(entries={7: ['f1', 'side', 'stop_pct']}, variants={},
                                                          exit_names=['f1'] + scalp.EXIT_STATE)))
    name = list(e.paper.accounts)[0]
    now = [t0 + 60]
    quotes = {'AUSDT': dict(bid=10.0, ask=10.0, t=now[0])}
    e.feed = SimpleNamespace(now=lambda: now[0], quotes=quotes)
    e.market_row = lambda sym: (['f1', 'm15_atr_14'], np.array([0.5, 0.005], np.float32), 10.0, now[0])
    e.rings = {'AUSDT': None}
    from backend.vivaly.real import Real
    e.real = Real(Settings(), path=tmp_path / 'r.sqlite')
    closed = []

    async def ai_close(sym, reason='AI_EXIT'):
        closed.append((sym, reason))

    e.real.ai_close = ai_close
    decision = dict(target=scalp.TARGET, t=t0, expected_pct=0.2)
    assert e.paper.open(name, 'AUSDT', 'LONG', 10.0, 10.0, 2.0, t0, dict(decision))
    e.real.state['positions']['AUSDT'] = dict(account='REAL', symbol='AUSDT', side='LONG', entry=10.0, opened=t0,
                                              best=10.0, worst=10.0, stop_pct=2.0, stop=9.8, decision=dict(decision))
    for minute, price in ((1, 10.0), (2, 10.0), (3, 10.0), (4, 10.0), (5, 10.0)):
        now[0] = t0 + 60 * minute
        quotes['AUSDT'].update(bid=price, ask=price, t=now[0])
        asyncio.run(e.exits(now[0]))
    assert 'AUSDT' in e.paper.positions[name] and not closed
    now[0] = t0 + 360
    quotes['AUSDT'].update(bid=10.11, ask=10.11, t=now[0])    # +1.1 % in 5 minutes
    asyncio.run(e.exits(now[0]))
    assert closed == [('AUSDT', 'SPIKE')]
    assert 'AUSDT' not in e.paper.positions[name]
    assert [t['reason'] for t in e.paper.store.trades(name)] == ['SPIKE']
    assert e.real.state['positions']['AUSDT']['exit_log'][-1]['a'] == 'SPIKE'


def test_real_exit_checks_are_logged_every_minute(tmp_path):
    """Owner 29.10: the exit AI's checks of a real trade are kept with it (minute, value, quote, HOLD / AI_EXIT)."""
    import asyncio
    from types import SimpleNamespace

    class Exit:
        value = 0.3

        def predict(self, x, num_threads=1):
            return np.full(len(x), self.value)

    t0 = 1_790_000_040
    names = ['f1', 'm15_atr_14']
    ex = Exit()
    e = scalp_engine(tmp_path, Settings(), dict(id='m1', version='v1', entries={7: Entry()}, exit=ex,
                                                meta=dict(entries={7: ['f1', 'side', 'stop_pct']}, variants={},
                                                          exit_names=['f1'] + scalp.EXIT_STATE)))
    now = [t0 + 360]      # from minute 6: the exit AI may close (PR #174: not before minute 5)
    quotes = {'AUSDT': dict(bid=10.0, ask=10.01, t=now[0])}
    e.feed = SimpleNamespace(now=lambda: now[0], quotes=quotes)
    e.market_row = lambda sym: (names, np.array([0.5, 0.005], np.float32), 10.0, now[0])
    e.rings = {'AUSDT': None}
    from backend.vivaly.real import Real
    e.real = Real(Settings(), path=tmp_path / 'r.sqlite')     # not connected: its close is a no-op here
    e.real.state['positions']['AUSDT'] = dict(account='REAL', symbol='AUSDT', side='LONG', entry=10.0, opened=t0,
                                              best=10.0, worst=10.0, stop_pct=1.0, stop=9.9,
                                              decision=dict(target=scalp.TARGET, t=t0, expected_pct=0.2))
    asyncio.run(e.exits(t0 + 360))
    ex.value = -0.4
    now[0] += 60
    quotes['AUSDT']['t'] = now[0]
    asyncio.run(e.exits(t0 + 420))
    log = e.real.state['positions']['AUSDT']['exit_log']
    assert [(r['m'], r['v'], r['a']) for r in log] == [(6, 0.3, 'HOLD'), (7, -0.4, 'AI_EXIT')]
    assert log[0]['bid'] == 10.0 and log[0]['ask'] == 10.01


def test_engine_book_versions_paper_only(tmp_path):
    """Owner 29.10: B7 / B14 (+ order book) enter their own paper accounts from scalp_book_min_pred_pct, never real,
    and the panel gets their best prediction."""
    import asyncio
    from types import SimpleNamespace
    s = Settings(scalp_book_min_pred_pct=-0.2)
    t0 = 1_790_000_040
    names = ['f1', 'm15_atr_14']
    matrix = np.array([[0.9, 0.005], [-0.1, 0.005], [0.15, 0.005]], np.float32)
    coins = ['AUSDT', 'BUSDT', 'CUSDT']
    entry_names = ['f1', 'side', 'stop_pct']
    e = scalp_engine(tmp_path, s, dict(id='m1', version='v1', entries={7: Entry(), 14: Entry()}, book={7: Entry(), 14: Entry(-1.0)},
                                       exit=None, meta=dict(entries={7: entry_names, 14: entry_names},
                                                            book_entries={7: entry_names, 14: entry_names}, variants={})))
    e.feed = SimpleNamespace(now=lambda: t0, quotes={c: dict(bid=10.0, ask=10.01, t=t0) for c in coins})
    asyncio.run(e.enter_scalp(t0, t0, coins, names, matrix, {}, []))
    p = e.paper.positions
    assert set(p['B7']) == {'AUSDT', 'BUSDT', 'CUSDT'} and set(p['B14']) == {'AUSDT', 'BUSDT', 'CUSDT'}
    assert p['B7']['AUSDT']['decision']['book'] and p['B7']['AUSDT']['decision']['days'] == 7
    assert e.scalp_now['book']['7']['symbol'] == 'AUSDT' and e.scalp_now['book']['7']['above'] == 3
    assert not e.real.state['positions'] and e.scalp_pick['days'] in (7, 14)


def test_restart_keeps_training_schedule(tmp_path, monkeypatch):
    """Owner 29.10 (CPU): after a restart the last training's start counts, no training at once."""
    import time
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    monkeypatch.setattr(scalp, 'REPORT', tmp_path / 'scalp_training.json')
    s = Settings()
    assert s.scalp()
    eng = SimpleNamespace(settings=s, training=dict(running=False, last_start=None, last_report=None))
    Engine.resume_schedule(eng)                       # never trained: the first training starts at once
    assert eng.training['last_start'] is None
    started = time.time() - 600
    scalp.REPORT.write_text(json.dumps(dict(started=started, next_every_s=1800)), encoding='utf8')
    Engine.resume_schedule(eng)
    assert eng.training['last_start'] == started and eng.training['last_report']['next_every_s'] == 1800


def test_evaluator_rows_are_signed_by_the_trade():
    names = ['x'] + scalp.EVAL_FEATURES
    m = np.zeros((2, len(names)), np.float32)
    m[:, names.index('m5_ret_3')] = 0.02
    m[:, names.index('m15_donchian_55')] = 0.9
    m[:, names.index('m60_rsi_14')] = 70.0
    m[:, names.index('m5_vol_z')] = 3.0
    x = scalp.eval_rows(names, m, [0, 1], [1.0, -1.0], [2.0, 3.0], [-0.1, 0.2], 14)
    col = lambda n: scalp.EVAL_NAMES.index(n)
    assert x.shape == (2, len(scalp.EVAL_NAMES)) and len(scalp.EVAL_NAMES) <= 26
    assert np.allclose(x[:, col('days')], [14, 14])                    # owner 30.10: the version of the prediction
    old = scalp.eval_rows(names, m, [0, 1], [1.0, -1.0], [2.0, 3.0], [-0.1, 0.2], 14, scalp.EVAL_NAMES_V1)
    assert old.shape == (2, len(scalp.EVAL_NAMES_V1))                  # an evaluator learned before 'days' still counts
    x = x[:, :-1]
    assert np.allclose(x[:, col('m5_ret_3')], [0.02, -0.02])            # the same rise: with a long, against a short
    assert np.allclose(x[:, col('m15_donchian_55')], [0.9, 0.1])        # near the high: far for a long, near the short's "low"
    assert np.allclose(x[:, col('m60_rsi_14')], [70.0, 30.0]) and np.allclose(x[:, col('m5_vol_z')], [3.0, 3.0])
    assert np.allclose(x[:, -3:], [[1, 2, -0.1], [-1, 3, 0.2]])
    assert scalp.eval_rows(['x'], m, [0], [1.0], [1.0], [0.0]) is None   # a missing feature: no score, no entry


def test_exit_outcome_first_close_from_minute_5_else_hold():
    cards = dict(trade=np.array([1, 1, 1, 2, 2, 2, 3]), minute=np.array([6, 4, 5, 4, 5, 6, 7]),
                 now=np.array([0.3, 0.1, 0.2, 1.0, 2.0, 3.0, 9.0], np.float32), hold=np.full(7, -1.5, np.float32))
    got = scalp.exit_outcome(cards, np.array([-1, -1, 1, 1, 1, 1, np.nan], np.float32))
    assert np.isclose(got[1], 0.3) and np.isclose(got[2], -1.5) and 3 not in got     # minute 4 does not count; no model


def test_exit_outcome_gate_holds_a_close_on_owner_30_10():
    cards = dict(trade=np.array([1, 1, 1]), minute=np.array([5, 6, 7]),
                 now=np.array([0.1, 0.2, 0.3], np.float32), hold=np.full(3, -1.0, np.float32))
    pred = np.array([-1, -1, -1], np.float32)
    assert np.isclose(scalp.exit_outcome(cards, pred)[1], 0.1)
    assert np.isclose(scalp.exit_outcome(cards, pred, np.array([0.5, np.nan, -0.1], np.float32))[1], 0.2)
    assert np.isclose(scalp.exit_outcome(cards, pred, np.array([0.5, 0.5, 0.5], np.float32))[1], -1.0)


def test_oof_trades_every_versions_own_predictions_owner_30_10(monkeypatch):
    # rows 0..3; version 7 wants rows 0, 1 (LONG), version 14 rows 1 (LONG, the same trade) and 2 (SHORT)
    got = {7: (np.array([0, 1, 3]), np.array([1.0, 1.0, 1.0]), np.array([-0.1, -0.3, -0.9])),
           14: (np.array([1, 2]), np.array([1.0, -1.0]), np.array([-0.2, -0.5]))}
    monkeypatch.setattr(scalp, 'version_preds', lambda *a: got)
    monkeypatch.setattr(scalp, 'EXIT_MIN_TRADES', 2)

    class Eval:
        def feature_name(self):
            return scalp.EVAL_NAMES

        def predict(self, x, num_threads=1):
            return x[:, scalp.EVAL_NAMES.index('entry_pred')] + 0.25        # passes predictions above -0.25

    class Data:
        names = scalp.EVAL_FEATURES
        matrix = np.zeros((4, len(names)), np.float32)
        stop = np.ones(4, np.float32)

    s = Settings()
    trades, cands, info = scalp.oof_trades(Data, s, np.random.default_rng(0), 0, 0, 0, {}, Eval())
    assert info['source'] == 'evaluator_count' and info['versions'] == {7: 3, 14: 2}
    key = sorted(zip(trades['row'].tolist(), trades['side'].tolist()))
    assert key == [(0, 1.0), (1, 1.0), (2, -1.0)]                     # row 1 LONG once; row 3 below the floor
    assert int(trades['exit'].sum()) == 2                             # the exit AI learns 2 (EXIT_MIN_TRADES), drawn at random
    assert sorted(cands['days'].tolist()) == [7, 7, 14, 14]
    one = cands['trade'][cands['row'] == 1]
    assert len(one) == 2 and one[0] == one[1]                         # both versions' candidate -> the same trade
    cards = dict(trade=np.arange(3), minute=np.full(3, 10), now=np.array([0.5, 0.6, 0.7], np.float32),
                 hold=np.zeros(3, np.float32))
    pool = scalp.eval_cards(cands, cards, np.full(3, -1.0, np.float32), s)
    assert len(pool['row']) == 4 and set(pool['days'].tolist()) == {7, 14}
    assert np.allclose(pool['net'][pool['row'] == 1], trades['row'].tolist().index(1) * 0.1 + 0.5)


def test_exit_oof_trades_learn_what_the_evaluator_passes():
    class Eval:
        def predict(self, x, num_threads=1):
            return x[:, -1]                                                         # its score = the entry prediction

    class Data:
        names = scalp.EVAL_FEATURES
        matrix = np.zeros((3, len(names)), np.float32)
        stop = np.ones(3, np.float32)

    s = Settings(scalp_eval_min_per_day=None)
    c = dict(row=np.arange(3), side=np.ones(3), pred=np.array([0.3, -0.2, -0.7]))
    Data.time, Data.symbol = np.array([60.0, 120.0, 180.0]), np.array(['A', 'B', 'C'])
    got = scalp.eval_trades(Data, {7: ({}, {}, c)}, Eval(), s)
    assert list(got['row']) == [0]                                                   # -0.2 not passed, -0.7 below the floor
    # owner 2.11 (01:51 PC): with «30 trades a day» the check trades come from the picked threshold, so the exit AI and
    # the evaluator get a check even when nothing passes the fixed one
    c['pred'] = np.array([-0.3, -0.2, -0.7])
    Data.time = np.array([60.0, 3600.0, 7200.0])                                     # one slot: an hour apart
    s, picked = Settings(scalp_eval_min_per_day=1.0, scalp_test_hours=48), {}
    got = scalp.eval_trades(Data, {7: ({}, {}, c)}, Eval(), s, picked=picked)
    assert sorted(got['row'].tolist()) == [0, 1] and picked['need'] == 2 and picked['value'] < -0.3
    assert picked['source'] == 'check_trades'
    assert len(scalp.eval_trades(Data, {7: ({}, {}, c)}, Eval(), Settings(scalp_eval_min_per_day=None))['row']) == 0


def test_exit_gate_rows_and_champion():
    names = ['x'] + scalp.EVAL_FEATURES
    f = np.zeros((2, len(names)), np.float32)
    f[:, names.index('m5_ret_3')] = 0.02
    state = np.zeros((2, len(scalp.EXIT_STATE)), np.float32)
    state[:, scalp.EXIT_STATE.index('pos_side')] = [1, -1]
    x = scalp.exit_gate_rows(names, f, state, [-0.1, -0.2])
    assert x.shape == (2, len(scalp.EXIT_GATE_NAMES)) and np.allclose(x[:, scalp.EXIT_GATE_NAMES.index('m5_ret_3')], [0.02, -0.02])
    assert np.allclose(x[:, -1], [-0.1, -0.2]) and scalp.exit_gate_rows(['x'], f, state, [0, 0]) is None
    s = Settings()
    run = lambda n, ai, h: dict(trades=n, ai=ai, halves=h)
    plain = run(30, 0.2, [0.2, 0.2])
    assert scalp.exit_gate_champion(run(30, 0.4, [0.3, 0.3]), None, plain, s)[0] is False
    assert scalp.exit_gate_champion(run(30, 0.1, [0.1, 0.1]), None, plain, s)[0] is False    # the first one goes in
    work = run(30, 0.2, [0.2, 0.2])
    assert scalp.exit_gate_champion(run(30, 0.29, [0.3, 0.3]), work, plain, s)[0] is True    # below +0.1
    assert scalp.exit_gate_champion(run(30, 0.4, [0.1, 0.7]), work, plain, s)[0] is True     # one half worse
    assert scalp.exit_gate_champion(run(9, 0.9, [1, 1]), None, plain, s)[0] is True          # below 5 trades a day
    assert scalp.exit_gate_champion(run(30, 0.4, [0.3, 0.3]), run(30, 0.35, [0.3, 0.3]), plain, s)[0] is True


def test_exit_check_gate_holds_a_close_on():
    class Exit:
        def predict(self, x, num_threads=1):
            return np.full(len(x), -1.0)

    class Gate:
        def predict(self, x, num_threads=1):
            return np.where(x[:, scalp.EXIT_GATE_NAMES.index('pos_minutes')] >= 8, -1.0, 1.0)   # holds on until minute 8

    names = scalp.EVAL_FEATURES
    n = len(scalp.EVAL_FEATURES)
    minute = np.array([5, 6, 7, 8, 9])
    state = np.zeros((5, len(scalp.EXIT_STATE)), np.float32)
    state[:, scalp.EXIT_STATE.index('pos_minutes')] = minute
    state[:, scalp.EXIT_STATE.index('pos_side')] = 1
    cards = dict(names=names, features=np.zeros((5, n), np.float32), state=state, trade=np.zeros(5, int), minute=minute,
                 now=np.array([0.5, 0.6, 0.7, 0.8, 0.9], np.float32), hold=np.full(5, -2.0, np.float32))
    booster, model_names = Exit(), names + scalp.EXIT_STATE
    assert np.isclose(scalp.exit_check(cards, booster, model_names)['ai'], 0.5)
    got = scalp.exit_check(cards, booster, model_names, Gate())
    assert np.isclose(got['ai'], 0.8) and got['minutes'] == 8


def test_champion_on_fresh_hours_owner_30_10():
    """2.5: the working model's numbers on the check hours after it went to work (shown only, not a condition)."""
    class Exit:
        def predict(self, x, num_threads=1):
            return np.full(len(x), -1.0)

    names = scalp.EVAL_FEATURES
    state = np.zeros((4, len(scalp.EXIT_STATE)), np.float32)
    cards = dict(names=names, features=np.zeros((4, len(names)), np.float32), state=state, trade=np.array([0, 0, 1, 1]),
                 minute=np.array([5, 6, 5, 6]), now=np.array([0.4, 0.1, -0.2, 0.3], np.float32), hold=np.zeros(4, np.float32),
                 t=np.array([100.0, 500.0]))
    got = scalp.exit_check(cards, Exit(), names + scalp.EXIT_STATE, since=300.0)
    assert got['fresh']['trades'] == 1 and np.isclose(got['fresh']['ai'], -0.2) and got['trades'] == 2
    assert 'fresh' not in scalp.exit_check(cards, Exit(), names + scalp.EXIT_STATE)
    assert scalp.model_time('20261030-120000') == 1793361600.0 and scalp.model_time(None) is None
    f = scalp.fresh_summary([0.5, -0.1], Settings(), 7.0)
    assert f['trades'] == 2 and np.isclose(f['mean'], 0.2) and np.isclose(f['deposit_pct'], 0.2)


def test_evaluator_champion_rule():
    s = Settings()
    new = lambda n, dep, h=(9.0, 9.0): dict(trades=n, mean=0.1, deposit_pct=dep, halves=list(h))
    old = dict(trades=30, mean=0.2, deposit_pct=1.0, halves=[0.5, 0.5])
    assert scalp.eval_champion(new(25, 0.1), None, s)[0] is False                # none in work: the new one
    assert scalp.eval_champion(dict(trades=0), None, s)[0] is False              # nothing better to keep
    assert scalp.eval_champion(new(19, 9.0), old, s)[0] is True                  # below 20 trades
    assert scalp.eval_champion(new(20, 0.2), dict(old, trades=5), s)[0] is False  # a working one below 20 counts as none
    assert scalp.eval_champion(new(20, 1.1, (0.6, 0.5001)), old, s)[0] is False  # +0.1 % of deposit in both halves passes
    assert scalp.eval_champion(new(20, 1.09), old, s)[0] is True
    assert scalp.eval_champion(new(20, 2.0, (2.0, 0.0)), old, s)[0] is True      # one half is not better


def test_accounts_o_replace_s_and_f(tmp_path):
    from backend.vivaly.paper import Paper, Store
    p = Paper(Store(tmp_path / 'v.sqlite'), Settings())
    assert {'O7', 'O14', 'O30'} <= set(p.accounts) and not {'S7', 'F7'} & set(p.accounts)
    assert (p.accounts['O7'].margin, p.accounts['O7'].leverage, p.accounts['O7'].max_positions) == (50, 5, 10)


def test_enter_eval_takes_what_the_evaluator_expects_above_zero(tmp_path):
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine

    class Eval:
        def predict(self, x, num_threads=1):
            return x[:, 0] * 100                             # the first feature, m5_ret_1 signed by the side

    s = Settings(scalp_days=[7])
    e = Engine.__new__(Engine)
    from backend.vivaly.paper import Paper, Store
    e.settings, e.paper = s, Paper(Store(tmp_path / 'v.sqlite'), s)
    e.model = dict(eval=Eval(), version='v99', meta=dict(champion={'7': dict(version='v94')}))
    coins = ['AUSDT', 'BUSDT', 'CUSDT', 'DUSDT']
    names = scalp.EVAL_FEATURES
    m = np.ones((4, len(names)), np.float32)
    m[:, 0] = [0.01, 0.01, -0.01, 0.05]
    pred = np.array([[-0.1, -0.3], [-0.3, -0.1], [-0.2, -0.3], [-0.7, -0.8]])        # D below the floor -0.6
    now = 1000.0
    e.feed = SimpleNamespace(quotes={c: dict(t=now, bid=10.0, ask=10.0) for c in coins})
    opened = []
    out = e.enter_eval(coins, names, m, np.full(4, 2.0), np.ones(4, bool), {7: pred}, dict(t=now - 1), now, opened, {})
    book = e.paper.positions['O7']
    assert set(book) == {'AUSDT'} and book['AUSDT']['side'] == 'LONG'                # B is a short against the rise
    assert out['7']['candidates'] == 3 and out['7']['above'] == 1 and np.isclose(book['AUSDT']['decision']['eval_pct'], 1.0)
    assert book['AUSDT']['decision']['version'] == 'v94'                             # the model that trades, not the training's number
    e.model = dict(eval=None)                                                        # not trained yet: no entries
    assert e.enter_eval(coins, names, m, np.full(4, 2.0), np.ones(4, bool), {7: pred}, dict(t=now - 1), now, [], {})['7']['candidates'] == 3


def test_real_takes_the_evaluator_signals_of_every_version(tmp_path):
    """Owner 30.10 (14:38 PC): real enters on the evaluator's signals of all versions, like the O accounts; one coin once,
    the highest score; the old threshold above 0 does not count."""
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine

    class Eval:
        def predict(self, x, num_threads=1):
            return x[:, 0] * x[:, 1] * 100                    # m5_ret_1 signed by the side x a per-row size

    class Real:
        armed = True

        def __init__(self):
            self.got = []

        def free_slots(self):
            return 2 - len(self.got)

        async def enter(self, sym, side, stop_pct, decision):
            self.got.append((sym, side, decision['days'], round(decision['eval_pct'], 2)))
            return True

    e = Engine.__new__(Engine)
    e.settings = Settings(scalp_days=[7, 14, 30])
    e.model = dict(eval=Eval(), version='v99', meta=dict(champion={'7': dict(version='v94')}))
    coins = ['AUSDT', 'BUSDT', 'CUSDT', 'DUSDT']
    names = scalp.EVAL_FEATURES
    m = np.ones((4, len(names)), np.float32)
    m[:, 0], m[:, 1] = [0.01, 0.02, -0.01, 0.03], 1.0
    at = lambda *v: np.array([[x, -0.9] for x in v])                                 # long predictions, all below 0
    preds = {7: at(-0.3, -0.9, -0.3, -0.9), 14: at(-0.3, -0.3, -0.9, -0.9), 30: at(-0.9, -0.9, -0.9, -0.9)}
    preds[30][3] = [-0.3, -0.9]
    now = 1000.0
    e.feed = SimpleNamespace(quotes={c: dict(t=now, bid=10.0, ask=10.0) for c in coins[:3]})
    out = e.eval_real(coins, names, m, np.full(4, 2.0), preds, dict(t=now - 1), now)
    assert [(v, sym, side, dec['days']) for v, sym, side, _, dec in sorted(out, key=lambda r: -r[0])] == [
        (2.0, 'BUSDT', 'LONG', 14), (1.0, 'AUSDT', 'LONG', 7), (1.0, 'AUSDT', 'LONG', 14)]    # C below 0, D no fresh quote
    # owner 30.10 (2.6): a version below 10 trades on the evaluator's check does not enter, paper and real alike
    check = dict(kept=False, new=dict(variants={'7': dict(trades=12), '14': dict(trades=3), '30': dict(trades=15)}))
    e.model = dict(eval=Eval(), version='v99', meta=dict(champion={'7': dict(version='v94')}, evaluator=check))
    out = e.eval_real(coins, names, m, np.full(4, 2.0), preds, dict(t=now - 1), now)
    assert [(sym, dec['days']) for _, sym, _, _, dec in out] == [('AUSDT', 7)]                 # 14 days: 3 trades
    assert e.eval_version_ok(14) is False and e.eval_version_ok(7) and e.eval_version_ok(30)
    e.model['meta']['evaluator'] = dict(kept=True, reason='нет проверки: остаётся действующий')
    assert e.eval_version_ok(14)                                                             # no numbers: no limit
    e.model = dict(eval=None)
    assert e.eval_real(coins, names, m, np.full(4, 2.0), preds, dict(t=now - 1), now) == []  # no evaluator: no signals


def test_new_entry_model_by_deposit_and_both_halves():
    s = Settings()
    old = dict(trades=30, mean=0.1, k_plus=0.9, deposit_pct=2.0, halves=[1.0, 1.0])
    new = lambda dep, a, b, n=30: dict(trades=n, mean=0.1, k_plus=0.1, deposit_pct=dep, halves=[a, b])
    assert scalp.champion_pick(new(2.1, 1.05, 1.05), old, s, 48)[0] is False        # K+ does not count any more
    assert scalp.champion_pick(new(2.09, 1.05, 1.04), old, s, 48)[0] is True         # below +0.1
    keep, why = scalp.champion_pick(new(3.0, 0.9, 2.1), old, s, 48)
    assert keep is True and 'половинах' in why                                       # worse in one half
    assert scalp.champion_pick(new(3.0, None, 3.0), old, s, 48)[0] is True           # no trades in a half loses
    assert scalp.champion_pick(new(3.0, 0.9, 2.1), old, Settings(scalp_champion_halves=False), 48)[0] is False
    assert scalp.champion_pick(new(9.0, 4.0, 5.0, 19), old, s, 48)[0] is True        # below 20 trades
    # owner 30.10: on the O-account check the minimum is scalp_champion_held_min_trades
    assert s.scalp_champion_held_min_trades == 10
    assert scalp.champion_pick(new(9.0, 4.0, 5.0, 19), old, s, 48, need=10)[0] is False
    assert scalp.champion_pick(new(9.0, 4.0, 5.0, 9), old, s, 48, need=10)[0] is True
    assert scalp.champion_pick(new(0.5, 0.2, 0.3, 10), dict(old, trades=9), s, 48, need=10)[0] is False
    assert scalp.champion_pick(new(0.5, 0.2, 0.3), dict(old, trades=5), s, 48)[0] is False   # a thin champion counts as none
    assert scalp.halves_better([0.1, 0.2], [None, 0.1]) and scalp.halves_better(None, [1, 1])
    assert not scalp.halves_better([0.1, 0.1], [0.1, 0.0])


def test_rollback_verdict_and_paper_trades(tmp_path, monkeypatch):
    from backend.vivaly.paper import Paper, Store
    s = Settings()
    assert scalp.rollback_verdict([0.1] * 24, [1.0] * 30, s)[0] == 'wait'
    assert scalp.rollback_verdict([0.1] * 25, [0.4] * 25, s)[0] == 'back'
    assert scalp.rollback_verdict([0.1] * 25, [0.39] * 25, s)[0] == 'stay'
    db = tmp_path / 'v.sqlite'
    p = Paper(Store(db), s)
    assert {'PE7', 'PX30'} <= set(p.accounts)
    assert p.open('PE7', 'XUSDT', 'LONG', 100.0, 100.0, 2.0, 1000.0, dict(target='scalp15'))
    p.close('PE7', 'XUSDT', 101.0, 'AI_EXIT', 2000.0, slip=False)
    monkeypatch.setattr(scalp, 'PAPER_DB', db)
    got = scalp.trade_net(['PE7', 'O7'], 900.0)
    assert len(got) == 1 and 0.7 < got[0] < 1.0 and scalp.trade_net(['PE7'], 1500.0) == []


def test_prev_models_are_saved_and_loaded(tmp_path, monkeypatch):
    import lightgbm as lgb
    monkeypatch.setattr(scalp, 'FOLDER', tmp_path)
    X = np.random.default_rng(1).normal(size=(200, 3))
    b = lgb.train(dict(verbose=-1, objective='regression'), lgb.Dataset(X, X[:, 0]), num_boost_round=3)
    prev = dict(entry={7: dict(entry=b, check=b, names=['a'], check_names=['a'], model='m', version='v1', champ_since=1.0,
                               since=2.0)},
                exit=dict(exit=b, exit_check=b, names=['e'], check_names=['e'], model='m', version='v1', trained=1.0, since=3.0))
    meta = scalp.save({}, None, dict(entries={}), prev=prev)
    got = scalp.prev_models()
    assert meta['rollback']['entry'][7]['version'] == 'v1' and got['entry'][7]['since'] == 2.0 and got['exit']['names'] == ['e']
    assert np.allclose(got['entry'][7]['entry'].predict(X), b.predict(X)) and got['exit']['exit'] is not None
    assert got['eval'] is None and got['exit_gate'] is None
    # owner 30.10 (2.7): the replaced evaluators are kept too
    prev.update(eval=dict(model_=b, check_=b, model='m', version='v2', since=4.0),
                exit_gate=dict(model_=b, check_=b, model='m', version='v3', since=5.0))
    meta = scalp.save({}, None, dict(entries={}), prev=prev)
    got = scalp.prev_models()
    assert meta['rollback']['eval'] == dict(model='m', version='v2', since=4.0) and got['exit_gate']['version'] == 'v3'
    assert np.allclose(got['eval']['model_'].predict(X), b.predict(X)) and got['exit_gate']['check_'] is not None


def test_evaluator_rollback_accounts_pv_pg_owner_30_10(tmp_path):
    """PV<d> takes the version's candidates through the replaced entry evaluator, PG<d> O's own entries."""
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    from backend.vivaly.paper import Paper, Store

    class Eval:
        def __init__(self, k):
            self.k = k

        def predict(self, x, num_threads=1):
            return x[:, 0] * self.k                    # the new one takes A (+), the old one B (k < 0)

    s = Settings()
    e = Engine.__new__(Engine)
    e.settings = s
    e.paper = Paper(Store(tmp_path / 'v.sqlite'), s)
    assert {'PV7', 'PG30'} <= set(e.paper.accounts)
    e.model = dict(eval=Eval(1.0), version='v9', meta={}, prev=dict(eval=dict(model_=Eval(-1.0)), exit_gate=dict(model_=None)))
    coins = ['AUSDT', 'BUSDT']
    names = scalp.EVAL_FEATURES
    m = np.ones((2, len(names)), np.float32)
    m[:, 0] = [0.5, -0.5]
    now = 1000.0
    e.feed = SimpleNamespace(quotes={c: dict(t=now, bid=10.0, ask=10.0) for c in coins})
    preds = {7: np.array([[-0.3, -0.9], [-0.3, -0.9]])}
    opened = []
    e.enter_eval(coins, names, m, np.full(2, 2.0), np.ones(2, bool), preds, dict(t=now - 1), now, opened, {})
    got = sorted((o['account'], o['symbol']) for o in opened)
    assert got == [('O7', 'AUSDT'), ('PG7', 'AUSDT'), ('PV7', 'BUSDT')]


def test_honest_champion_owner_31_10(monkeypatch):
    """31.10 («честная проверка»): the rule compares only the check hours after the working model went to work."""
    s = Settings(scalp_test_hours=48)
    # exit AI: the full window says «keep», the honest hours say «new»; too few honest trades: the working one stays
    champ = dict(id='20261030-120000', version='v7', exit=Const(0.0), exit_check=Const(0.0), meta=dict(exit_check_names=['a']))
    old = dict(trades=30, ai=0.9, halves=[1.5, 0.3], fresh=dict(trades=12, ai=0.1, halves=[0.1, 0.1]))
    monkeypatch.setattr(scalp, 'exit_check', lambda cards, booster, names, **kw: dict(old))
    new = lambda ai, fai, fn=12: dict(trades=30, ai=ai, halves=[ai, ai], fresh=dict(trades=fn, ai=fai, halves=[fai, fai]))
    got = scalp.exit_champion({}, new(0.5, 0.3), champ, s)
    assert not got['kept'] and got['honest']['old']['trades'] == 12            # +0.2 on honest hours, worse on all 48 h
    assert scalp.exit_champion({}, new(0.5, 0.15), champ, s)['kept']           # +0.05 < 0.1
    old['fresh'] = dict(trades=5, ai=-1.0, halves=[-1.0, -1.0])
    got = scalp.exit_champion({}, new(2.0, 2.0), champ, s)
    assert got['kept'] and got['reason'].startswith('рано судить')
    assert not scalp.exit_champion({}, new(2.0, 2.0), champ, Settings(scalp_test_hours=48, scalp_champion_fresh=False))['kept']
    # entry evaluator
    o = dict(trades=40, deposit_pct=50.0, halves=[45.0, 5.0], fresh=dict(trades=25, deposit_pct=2.0, halves=[1.0, 1.0]))
    n = lambda dep, fdep, h=(2.0, 2.0), fn=25: dict(trades=40, deposit_pct=dep, halves=[1, 1], fresh=dict(trades=fn, deposit_pct=fdep, halves=list(h)))
    assert scalp.eval_champion(n(10.0, 3.0), o, s)[0] is False
    assert scalp.eval_champion(n(10.0, 3.0, (3.0, 0.5)), o, s)[0] is True      # one honest half worse
    assert scalp.eval_champion(n(10.0, 3.0), dict(o, fresh=dict(trades=5, deposit_pct=-9.0, halves=[0, 0])), s)[1].startswith('рано')
    assert scalp.eval_champion(n(10.0, 3.0), dict(o, trades=5), s)[0] is False  # weak on all 48 h too: counts as none
    # exit evaluator
    run = lambda nn, ai, fai, fn=30: dict(trades=nn, ai=ai, halves=[ai, ai], fresh=dict(trades=fn, ai=fai, halves=[fai, fai]))
    plain = dict(trades=30, ai=0.0)
    assert scalp.exit_gate_champion(run(30, 0.1, 0.5), run(30, 0.6, 0.2), plain, s)[0] is False
    assert scalp.exit_gate_champion(run(30, 0.9, 0.25), run(30, 0.1, 0.2), plain, s)[0] is True
    assert scalp.exit_gate_champion(run(30, 0.9, 0.9), run(30, 0.1, 0.2, 3), plain, s)[1].startswith('рано')


def test_fresh_halves_and_ranking_owner_31_10():
    f = scalp.fresh_summary([1.0, -0.5, 0.2], Settings(), 10.0, [False, True, True])
    assert f['trades'] == 3 and np.allclose(f['halves'], [0.5, -0.15]) and np.isclose(f['total'], 0.7)
    assert scalp.fresh_mid([0.0, 100.0], 40.0) == 70.0 and scalp.fresh_mid([], 5.0) == 5.0
    assert scalp.rank_corr([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and scalp.rank_corr([1, 2], [1, 2]) is None
    v = np.arange(100.0)
    got = scalp.rank_split(v, v / 100)
    assert got['top'] > got['bottom'] and got['gap'] > 0.7 and got['rho'] == 1.0
    out = scalp.entry_ranking(None, {7: dict(since=1.0)}, None, Settings())   # broken input: never raises
    assert out['ok'] is None and 'error' in out


@pytest.mark.new_defaults
def test_ladder_take_and_protection_owner_1_11():
    """Owner 1.11 plan stage 1b (ladder.py): take max(0.28 %, 0.5 step); with a take above the minimum: break-even +0.02 %
    after costs from +0.28 %, +0.07 % 0.5 step further, then trailing 0.5 step behind the best price."""
    from backend.vivaly import ladder
    s = Settings()
    small = ladder.setup(dict(side='LONG', entry=100.0, stop_pct=0.4, stop=99.6, best=100.0), s)   # step 0.2 % -> take 0.28 %
    assert small['take_pct'] == 0.28 and not small['ladder']
    assert ladder.update(small, 100.27, s, 0) == (None, None) and ladder.update(small, 100.281, s, 0) == ('TAKE', None)
    p = ladder.setup(dict(side='SHORT', entry=100.0, stop_pct=4.0, stop=104.0, best=100.0), s)       # step 2 % -> take 1 %
    assert p['take_pct'] == 1.0 and p['ladder']
    p['best'] = 99.719                                                                               # +0.28 %: break-even
    reason, level = ladder.update(p, 99.719, s, 0)
    assert reason is None and np.isclose(ladder.net_pct(p, level, s), 0.02) and p['rung'] == 1
    p['stop'] = level
    assert ladder.update(p, 99.8, s, 1) == (None, None)                                             # never looser
    p['best'] = 99.0          # +1 %: owner 1.11 21:41 PC, a ladder trade has no take (it used to close here, before the
    assert ladder.update(p, 98.99, s, 2) == (None, None) and not ladder.has_take(p)      # 2nd step at 0.28 + 1 = 1.28 %)
    p['best'] = 98.7          # +1.3 %: past the 2nd step, the stop locks +0.07 % or trails
    reason, level = ladder.update(p, 98.7, s, 3)
    assert reason is None and p['rung'] >= 2 and ladder.net_pct(p, level, s) >= 0.07 - 1e-9
    wide = Settings(scalp_take_steps=1.5, scalp_trail_steps=1.0)                                     # take 3 %, trail 2 %
    q = ladder.setup(dict(side='LONG', entry=100.0, stop_pct=4.0, stop=96.0, best=100.0), wide)
    q['best'] = 101.281                                                                              # 0.28 + 0.5 step
    reason, level = ladder.update(q, 101.281, wide, 0)
    assert reason is None and q['rung'] == 2 and np.isclose(ladder.net_pct(q, level, wide), 0.07)
    # with the default trail (0.5 step) the trailing stop (+0.28 % gross) is already above +0.07 % at that point
    q = ladder.setup(dict(side='LONG', entry=100.0, stop_pct=4.0, stop=96.0, best=101.281), Settings(scalp_take_steps=1.5))
    reason, level = ladder.update(q, 101.281, s, 0)
    assert q['rung'] == 3 and np.isclose(level, 100.281)
    q['stop'], q['best'] = level, 102.5
    reason, level = ladder.update(q, 102.5, s, 100)
    assert q['rung'] == 3 and np.isclose(level, 101.5)                                               # 1 % = 0.5 step behind
    q['stop'], q['best'] = level, 102.6
    assert ladder.update(q, 102.6, s, 105) == (None, None)                                           # trailing: every 15 s
    r = ladder.setup(dict(side='LONG', entry=100.0, stop_pct=4.0, stop=96.0, best=100.0, take_be=True), s)
    assert ladder.update(r, 100.05, s, 0) == (None, None)
    assert ladder.update(r, ladder.net_price(r, 0.02, s) + 1e-6, s, 0)[0] == 'TAKE_BE'


@pytest.mark.new_defaults
def test_paper_take_ladder_and_minute_5_owner_1_11(tmp_path):
    from backend.vivaly.paper import Paper, Store
    s = Settings(scalp_limit_entry=False, scalp_limit_take=False)     # stage 1b: at market
    paper = Paper(Store(tmp_path / 'p.sqlite'), s)
    import time
    T = time.time() + 10
    dec = dict(target='scalp15', t=T)
    p = paper.open('O7', 'XUSDT', 'LONG', 99.99, 100.0, 4.0, T, dec)
    assert p['take_pct'] == 1.0 and p['margin'] == 100 and p['leverage'] == 10
    up = p['entry'] * 1.003
    assert paper.tick('XUSDT', up, up + 0.01, T + 1) == [] and p['rung'] == 1 and p['be_on']
    got = paper.tick('XUSDT', p['stop'], p['stop'] + 0.01, T + 2)                                         # back: break-even stop
    assert got and got[0]['reason'] == 'BREAKEVEN' and got[0]['pnl'] > 0
    assert paper.margin('O7') > 100                                                                   # profit reinvested
    p = paper.open('O7', 'XUSDT', 'LONG', 99.99, 100.0, 4.0, T + 3, dec)                                  # no coin pause
    assert paper.tick('XUSDT', p['entry'] * 1.0101, p['entry'] * 1.0102, T + 4) == []   # owner 1.11 21:41: no take, it trails
    assert p['rung'] == 1
    assert paper.tick('XUSDT', p['entry'] * 1.014, p['entry'] * 1.0141, T + 5) == [] and p['rung'] >= 2
    got = paper.tick('XUSDT', p['stop'], p['stop'] + 0.01, T + 6)                                          # back: the locked stop
    assert got and got[0]['pnl'] > 0
    p = paper.open('O7', 'YUSDT', 'LONG', 99.99, 100.0, 0.4, T + 7, dec)                                  # minimum take 0.28 %
    got = paper.tick('YUSDT', p['entry'] * 1.003, p['entry'] * 1.0031, T + 8)
    assert not p['ladder'] and got and got[0]['reason'] == 'TAKE'


@pytest.mark.new_defaults
def test_minute_5_rule_and_entry_filters_owner_1_11(tmp_path):
    from types import SimpleNamespace
    from backend.vivaly import ladder
    from backend.vivaly.engine import Ring
    s = Settings()
    e = scalp_engine(tmp_path, s, None)
    e.real = SimpleNamespace(armed=False, state=dict(positions={}), client=None, entry_days=0, max_leverage={'LOWUSDT': 8},
                             save=lambda: None)
    e.feed = SimpleNamespace(now=lambda: 1_790_000_000.0, mark={})
    q = dict(bid=99.5, ask=99.51)
    deep = ladder.setup(dict(symbol='A', side='LONG', entry=100.0, stop_pct=2.0, stop=98.0), s)
    assert e.min5_rule('O7', deep, q, 4) is False and deep.get('min5') is None                       # not before minute 5
    assert e.min5_rule('O7', dict(deep), dict(bid=99.3, ask=99.31), 5) is True                       # -0.86 % < -0.6 %
    small = ladder.setup(dict(symbol='A', side='LONG', entry=100.0, stop_pct=2.0, stop=98.0), s)
    assert e.min5_rule('O7', small, dict(bid=99.9, ask=99.91), 5) is False and small['take_be']
    assert e.min5_rule('O7', small, dict(bid=99.0, ask=99.01), 6) is False                           # once per trade
    coins = ['AUSDT', 'LOWUSDT', 'THINUSDT', 'FUNDUSDT', 'SPIKEUSDT']
    names = ['qv_log_1440']
    matrix = np.log1p(np.array([[1e9], [1e9], [1e5], [1e9], [1e9]]))
    atr = np.full(5, 0.002)
    now = e.feed.now()
    e.feed.mark = {'FUNDUSDT': dict(T=now + 60)}
    t = np.arange(10) * 60
    x = np.full((10, len(COLS)), 100.0)
    spike = x.copy()
    spike[-2, C['high']], spike[-2, C['low']] = 100.2, 99.8                                          # 0.4 % = 2 x ATR15
    e.rings = {'AUSDT': Ring(1440, t, x), 'SPIKEUSDT': Ring(1440, t, spike)}
    info = {}
    keep = e.scalp_filters(coins, names, matrix, atr, info)
    assert list(keep) == [True, False, False, False, False]
    assert info['filtered'] == dict(leverage=1, volume=1, funding=1, anomaly=1)


@pytest.mark.new_defaults
def test_paper_limit_entry_and_take_owner_1_11(tmp_path):
    """Owner 1.11 plan stage 1c: paper's limit entry at the bid (long) waits 60 s and fills once the price trades at it (maker
    fee, no slippage); the take is a limit too: filled at its price once the price trades past it. A miss is followed as a
    market entry: a good miss reached that entry's take."""
    import time
    from backend.vivaly import limits
    from backend.vivaly.paper import Paper, Store
    s = Settings()
    store = Store(tmp_path / 'p.sqlite')
    paper = Paper(store, s)
    paper.misses = limits.Misses(store, s)
    T = time.time() + 10
    dec = dict(target='scalp15', t=T)
    p = paper.open('O7', 'XUSDT', 'LONG', 99.99, 100.0, 0.4, T, dec)              # the minimum take (a ladder trade has none)
    assert p['pending'] and p['entry'] == 99.99 and p['fee_in'] == s.maker_fee
    assert paper.tick('XUSDT', 99.99, 100.0, T + 1) == [] and p['pending']             # nobody sold to us yet
    assert paper.tick('XUSDT', 99.98, 99.99, T + 2) == [] and not p['pending']         # the ask came down to our bid
    take = 99.99 * 1.0028
    assert paper.tick('XUSDT', take, take + 0.01, T + 3) == []                         # at the take: not yet past it
    (t,) = paper.tick('XUSDT', take + 0.01, take + 0.02, T + 4)
    assert t['reason'] == 'TAKE' and t['exit'] == pytest.approx(take)
    assert t['fees'] == pytest.approx((99.99 + take) * t['qty'] * s.maker_fee)
    assert paper.misses.stats['O7']['filled'] == 1
    p = paper.open('O7', 'XUSDT', 'LONG', 99.99, 100.0, 4.0, T + 5, dec)                # missed: the price ran away
    assert paper.tick('XUSDT', 101.5, 101.51, T + 20) == [] and p['pending']
    paper.misses.quote('XUSDT', 101.5, 101.51, T + 20)                                  # the engine passes every quote
    assert paper.tick('XUSDT', 101.5, 101.51, T + 66) == [] and 'XUSDT' not in paper.positions['O7']
    st = paper.misses.stats['O7']
    assert st['missed'] == 1 and st['good'] == 1 and st['good_pct'] > 0               # a market entry would have taken 1 %


@pytest.mark.new_defaults
def test_fresh_start_counts_only_trades_of_the_plan_owner_1_11(tmp_path):
    """Owner 1.11: the «Скальп 15» accounts start again from the first start of the plan's code: statistics and reinvest
    count only trades opened since then, older open trades are closed once (PLAN_RESET) and do not count."""
    import time
    from backend.vivaly.paper import Paper, Store
    s = Settings(scalp_limit_entry=False)
    store = Store(tmp_path / 'p.sqlite')
    store.add_trade(dict(account='O7', symbol='OLDUSDT', opened=time.time() - 3600, closed=time.time() + 1, pnl=-30.0,
                         fees=1.0, funding=0.0))
    paper = Paper(store, s)
    since = paper.since('O7')
    assert since and paper.since('A') is None
    assert paper.margin('O7') == 100.0 and store.summary('O7', opened_since=since)['trades'] == 0
    assert paper.old_rules('O7', dict(opened=since - 10)) and not paper.old_rules('O7', dict(opened=since + 1))
    assert [t['symbol'] for t in store.trades('O7', opened_since=since)] == []


@pytest.mark.new_defaults
def test_rule_path_follows_the_live_rules_owner_1_11():
    """Owner 1.11 (22:25 PC): the exit AI's cards, the evaluator's labels and the checks hold a trade like the bot: take,
    ladder, minute 5, spike, 60-minute limit."""
    s = Settings()
    assert scalp.rule_horizon(s) == 60 and scalp.rule_horizon(Settings(scalp_time_limit_min=None)) == scalp.EXIT_MAX_MIN
    market, take_cost = scalp.rule_costs(s)
    assert np.isclose(market, 2 * (s.taker_fee + s.slippage)) and np.isclose(take_cost, s.taker_fee + s.slippage + s.maker_fee)
    # 1. a small-step coin (stop 0.4 %): the minimum take 0.28 % is a resting limit, filled once the price trades past it
    t, x = flat(200)
    x[12:, C['high']] = 100.29
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([0.4]), s)
    assert scalp.REASONS[rp['reason'][0]] == 'TAKE' and rp['end'][0] == 1 and np.isclose(rp['result'][0], 0.0028)
    assert np.isclose(rp['cost'][0], take_cost)
    # 2. flat to the end: closed by the time limit at minute 60
    t, x = flat(200)
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([0.4]), s)
    assert scalp.REASONS[rp['reason'][0]] == 'TIME' and rp['end'][0] == 59 and np.isclose(rp['result'][0], 0.0)
    # 3. minute 5 deep against us (-1 % > 0.6 % after costs): MIN5 at the close of minute 5
    t, x = flat(200)
    for k in ('open', 'high', 'low', 'close'):
        x[13:, C[k]] = 99.0
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([2.0]), s)
    assert scalp.REASONS[rp['reason'][0]] == 'MIN5' and rp['end'][0] == 4 and np.isclose(rp['result'][0], -0.01)
    # 4. minute 5 slightly below 0: the take moves to break-even + 0.02 % (also for a ladder trade), then filled
    t, x = flat(200)
    for k in ('open', 'high', 'low', 'close'):
        x[13:, C[k]] = 99.9
    x[20:, C['high']] = 100.5
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([2.0]), s)
    be = s.taker_fee + s.maker_fee + s.scalp_be_net_pct / 100
    assert scalp.REASONS[rp['reason'][0]] == 'TAKE_BE' and rp['end'][0] == 9 and np.isclose(rp['result'][0], be)
    # 5. a ladder trade (stop 2 %, step 1 %): +0.28 % -> break-even stop, +0.78 % -> lock / trailing 0.5 step, then back
    t, x = flat(200)
    for k in ('open', 'high', 'low', 'close'):
        x[12:, C[k]] = 101.0                        # +1 % at minute 2 -> stop trails to 100.5
        x[14:, C[k]] = 100.2                        # back below the trailing stop at minute 4 (gap: filled at the open)
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([2.0]), s)
    assert scalp.REASONS[rp['reason'][0]] == 'LADDER' and rp['end'][0] == 3 and np.isclose(rp['result'][0], 0.002)
    # 6. the hard stop first, inside a minute (conservative), a short
    t, x = flat(200)
    x[11, C['high']] = 102.5
    x[11, C['low']] = 97.0
    rp = scalp.rule_path(x, x, np.array([10]), -1.0, np.array([2.0]), s)
    assert scalp.REASONS[rp['reason'][0]] == 'STOP' and rp['end'][0] == 0 and np.isclose(rp['result'][0], -0.02)
    # 7. a spike: +0.5 stop within 5 minutes above 0 after costs, a ladder trade that has no take
    t, x = flat(200)
    for k in ('open', 'high', 'low', 'close'):
        x[17:, C[k]] = 100.26                       # minute 7 (>= 5): +0.26 % < the take 0.28, run 0.26 >= 0.5 x 0.4 %
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([0.4]), Settings(scalp_min5_min=None))
    assert scalp.REASONS[rp['reason'][0]] == 'SPIKE' and rp['end'][0] == 6 and np.isclose(rp['result'][0], 0.0026)
    # 8. with the rules off (the old labels): only the stop and EXIT_MAX_MIN
    old = Settings(scalp_take_min_pct=None, scalp_min5_min=None, scalp_spike_stop=None, scalp_time_limit_min=None)
    t, x = flat(400)
    rp = scalp.rule_path(x, x, np.array([10]), 1.0, np.array([0.4]), old)
    assert rp['reason'][0] == 0 and rp['end'][0] == scalp.EXIT_MAX_MIN and rp['horizon'] == scalp.EXIT_MAX_MIN


def test_fit_continues_the_working_model_owner_1_11(monkeypatch):
    # owner 1.11 («год плюс дообучение»): the challenger = the working booster + scalp_fine_rounds trees on the new rows,
    # so nothing learned before is forgotten; other feature names are refused; rows above max_rows are sampled
    rng = np.random.default_rng(3)
    m = rng.normal(size=(4000, 5)).astype(np.float32)
    stop = rng.uniform(0.5, 3, 4000).astype(np.float32)
    sides = [(np.arange(4000), 1.0), (np.arange(4000), -1.0)]
    cols = np.array([0, 1, 3])
    rows = scalp.TrainRows(m, stop, sides, cols)
    y = m[np.r_[np.arange(4000), np.arange(4000)], 0] * rows.sign + rng.normal(size=8000)
    names = ['a', 'b', 'd'] + scalp.ENTRY_EXTRA
    monkeypatch.setattr(scalp, 'ROUNDS', 12)
    monkeypatch.setattr(scalp, 'PARAMS', dict(scalp.PARAMS, min_data_in_leaf=20))
    base = scalp.fit(rows, y, names)
    assert base.num_trees() == 12
    tuned = scalp.fit(rows, y, names, init_model=base, rounds=7, max_rows=3000, rng=rng)
    assert tuned.num_trees() == 19 and list(tuned.feature_name()) == names
    # the first 12 trees are the working model's own
    assert tuned.model_to_string().split('Tree=12')[0].split('feature_importances')[0].count('Tree=') == 12
    with pytest.raises(ValueError):
        scalp.fit(rows, y, ['a', 'b', 'c'] + scalp.ENTRY_EXTRA, init_model=base, rounds=3)
    s = Settings(scalp_fine_rounds=7, scalp_fine_rows=20_000)
    kw = scalp.fine_tune(s, base, names)
    assert kw == dict(init_model=base, rounds=7, max_rows=20_000)
    assert scalp.fine_tune(s, None, names) is None
    assert scalp.fine_tune(Settings(scalp_fine_tune=False), base, names) is None
    assert scalp.fine_tune(s, base, ['m1_ret_1', 'b'] + scalp.ENTRY_EXTRA) is None   # a 1-minute-candle model counts as none
    info = scalp.tuned_info(tuned, base, 'v3')
    assert info == {'from': 'v3', 'trees': 19, 'base_trees': 12}


def test_exit_fit_continues_the_working_exit_model_owner_1_11(monkeypatch):
    rng = np.random.default_rng(4)
    f = rng.normal(size=(3000, 6)).astype(np.float32)
    state = rng.normal(size=(3000, len(scalp.EXIT_STATE))).astype(np.float32)
    label = f[:, 0] * state[:, 0] + rng.normal(size=3000)
    cards = dict(features=f, state=state, label=label, names=[f'f{i}' for i in range(6)])
    monkeypatch.setattr(scalp, 'ROUNDS', 10)
    monkeypatch.setattr(scalp, 'PARAMS', dict(scalp.PARAMS, min_data_in_leaf=20))
    base, names = scalp.exit_fit(cards, np.random.default_rng(1))
    tune = dict(init_model=base, rounds=5, max_rows=2000)
    tuned, n2 = scalp.exit_fit(cards, np.random.default_rng(2), tune=tune, use=names)
    assert n2 == names and tuned.num_trees() == 15
    # a working model with a feature that is not computed any more: a new model from scratch
    fresh, n3 = scalp.exit_fit(cards, np.random.default_rng(2), tune=tune, use=['gone', 'f1'] + scalp.EXIT_STATE)
    assert fresh.num_trees() == 10 and 'gone' not in n3

def test_oof_trades_exit_ai_trades_not_picked_by_the_working_evaluator_owner_1_11_audit_o2(monkeypatch):
    # 400 candidates; the evaluator passes only the 100 with the highest prediction (it "remembers" them): the exit AI
    # learns 100 trades (the count), drawn from all candidates, not the evaluator's top
    n = 400
    pred = np.linspace(-0.6, 0.5, n)
    monkeypatch.setattr(scalp, 'version_preds', lambda *a: {7: (np.arange(n), np.ones(n), pred)})
    monkeypatch.setattr(scalp, 'EXIT_MIN_TRADES', 10)

    class Eval:
        def feature_name(self):
            return scalp.EVAL_NAMES

        def predict(self, x, num_threads=1):
            return np.where(x[:, scalp.EVAL_NAMES.index('entry_pred')] > pred[n - 101], 1.0, -1.0)

    class Data:
        names = scalp.EVAL_FEATURES
        matrix = np.zeros((n, len(names)), np.float32)
        stop = np.ones(n, np.float32)

    trades, _, info = scalp.oof_trades(Data, Settings(), np.random.default_rng(1), 0, 0, 0, {}, Eval())
    picked = trades['row'][trades['exit']]
    assert len(picked) == 100 and info['trades'] == 100
    assert (picked < n - 100).sum() > 50                              # most come from outside the evaluator's top 100


def test_pick_threshold_owner_2_11():
    # the highest threshold not above the start that gives `need` trades; none does: the lowest score (every candidate)
    scores = np.linspace(-1.0, 0.5, 301)
    trades = lambda t: int((scores > t).sum()) // 10
    got = scalp.pick_threshold(scores, trades, need=15, start=0.0)          # 10 trades above 0: it has to go lower
    assert got['need'] == 15 and got['trades'] >= 15 and got['value'] < 0.0 and got['tried'] > 1
    assert trades(got['value']) >= 15 and trades(got['value'] + 0.06) < 15
    assert scalp.pick_threshold(scores, trades, need=5, start=0.0) == dict(value=0.0, trades=10, need=5, tried=1)
    assert scalp.pick_threshold(scores, trades, need=0, start=0.1)['value'] == 0.1
    low = scalp.pick_threshold(scores, trades, need=10 ** 6, start=0.0)
    assert low['value'] < -1.0 + 1e-6 and low['trades'] == trades(low['value']) == 30
    assert scalp.pick_threshold([], trades, need=5, start=0.0)['value'] == 0.0


def test_eval_min_follows_the_picked_threshold_owner_2_11():
    from backend.vivaly.engine import Engine
    class E:
        eval_min = Engine.eval_min
        settings = Settings(scalp_eval_min_pct=-0.1)
        model = {'meta': {'eval_threshold': -0.37}}
    assert E().eval_min() == -0.37
    E.model = {'meta': {}}
    assert E().eval_min() == -0.1


@pytest.mark.rr_defaults
def test_rr_take_three_stops_and_honest_label_owner_2_11():
    # owner 2.11 «1 к 3»: stop 1 x ATR15, take 3 x the stop (limit, maker), nothing else; the entry AI learns that trade's
    # net after costs without penalties
    s = Settings()
    assert s.scalp_rr == 3 and s.scalp_stop_atr15 == 1 and s.scalp_loss_mult == s.scalp_stop_mult == 1
    assert not s.scalp_eval and not s.scalp_exit_ai and s.scalp_min5_min is None and s.scalp_spike_stop is None
    assert [a.name for a in s.scalp_accounts()] == ['S7'] and s.scalp_accounts()[0].margin == 100
    market, take = scalp.rule_costs(s)
    t, x = flat(400)
    x[21:, C['high']] = 102.0                        # past +3 % x 0.5 stop = +1.5 % at minute 11
    x[21:, C['close']] = x[21:, C['open']] = 101.0
    net, y, held, _, _ = scalp.entry_labels(t, x, x, np.array([10]), np.array([0.5]), s)['LONG']
    assert held[0] == 11 and np.isclose(net[0], 1.5 - take * 100, atol=1e-4) and np.isclose(y[0], net[0])
    t, x = flat(400)
    x[15, C['low']] = 99.0                           # the stop at minute 5: the loss as it is (no x3)
    net, y, held, _, _ = scalp.entry_labels(t, x, x, np.array([10]), np.array([0.5]), s)['LONG']
    assert held[0] == 5 and np.isclose(net[0], -0.5 - market * 100, atol=1e-4) and np.isclose(y[0], net[0])
    t, x = flat(400)                                 # neither: closed at minute 240 (the time limit)
    net, y, held, _, _ = scalp.entry_labels(t, x, x, np.array([10]), np.array([0.5]), s)['LONG']
    assert held[0] == 240 and np.isclose(net[0], -market * 100, atol=1e-4)
    p = ladder.setup(dict(side='LONG', entry=100.0, stop_pct=0.5), s)
    assert p['take_pct'] == 1.5 and p['ladder'] is False
