import numpy as np
import pytest
from backend.ada_bot import night_search as n


def fixture():
    times = 86400. + np.arange(48)*300
    minute_time = 86400. + np.arange(240)*60
    a = np.column_stack([minute_time, np.ones((240, 4)), np.ones((240, 3))])
    atr = np.full(48, .01)
    p = np.zeros(48); p[0] = 1
    policy = dict(stop_atr=2., trail_atr=0., activation_r=1., flow_after=0)
    return a, times, atr, np.ones(48), np.ones(48), p, .5, policy, 2


def test_exact_fees_and_next_open():
    args = fixture()
    result, trades = n.simulate(*args)
    assert result['trades'] == 1
    trade = trades[0]
    assert trade['entry_time'] == args[1][0]
    assert trade['exit_time'] - trade['entry_time'] == 7200
    buy = 1.0001*1.0002; sell = .9999*.9998
    assert trade['net_return'] == pytest.approx(sell/buy-1-.0005*(1+sell/buy))
    assert trade['net_return'] < 0


def test_gap_stop_no_impossible_stop_fill():
    args = fixture(); args[0][10, 1:5] = .95
    _, trades = n.simulate(*args)
    assert trades[0]['reason'] == 'STOP_GAP'
    assert trades[0]['exit'] < .95


def test_intrabar_stop_precedes_high_and_future_trailing():
    args = fixture(); args[7]['trail_atr'] = 1.5
    args[0][0, 2] = 1.20; args[0][0, 3] = .97
    _, trades = n.simulate(*args)
    assert trades[0]['reason'] == 'STOP'
    assert trades[0]['net_return'] < 0


def test_dynamic_flow_exit_closed_bar_only():
    args = fixture(); args[7]['flow_after'] = 30
    args[3][6] = -1; args[4][6] = .5
    _, trades = n.simulate(*args)
    assert trades[0]['reason'] == 'FLOW_FADE'
    assert trades[0]['exit_time'] == args[1][6]


def test_trailing_activates_on_closed_bar_and_uses_gap_open():
    args = fixture(); args[7]['trail_atr'] = 1.; args[7]['activation_r'] = .5
    # A high inside the signal's following minute must not retroactively raise its stop.
    args[0][0, 2] = 1.04
    args[0][1:5, 1:5] = 1.03
    # At the first new closed 5m snapshot the raised stop is above this gap open.
    args[0][5, 1:5] = 1.01
    _, trades = n.simulate(*args)
    assert trades[0]['exit_time'] == args[1][1]
    assert trades[0]['reason'] == 'STOP_GAP'
    assert trades[0]['exit'] < 1.01


def test_sequential_positions_and_boundary():
    args = fixture(); args[5][:] = 1
    _, trades = n.simulate(*args)
    assert len(trades) == 1  # second full 2h trade would cross end of supplied period
    assert all(t['exit_time'] < args[0][-1, 0]+60 for t in trades)


def test_future_management_cannot_change_earlier_exit():
    args = fixture(); args[0][10, 3] = .97
    _, before = n.simulate(*args)
    args[2][10:] = 100; args[3][10:] = -1
    args[0][30:, 1:5] *= 10
    _, after = n.simulate(*args)
    assert before == after


def test_purged_folds_and_final_holdout():
    times = np.arange(10000)*300
    for boundaries in n.PROTOCOL['folds'] + [n.PROTOCOL['final_split']]:
        fit, cal, evaluation = n.split(times, boundaries)
        assert times[fit[-1]] + 21600 < times[cal[0]]
        assert times[cal[-1]] + 21600 < times[evaluation[0]]
    assert n.split(times, n.PROTOCOL['folds'][-1])[2][-1] < n.split(times,n.PROTOCOL['final_split'])[2][0]


def test_training_deterministic_and_evaluation_labels_unused(monkeypatch):
    from threadpoolctl import threadpool_limits
    monkeypatch.setitem(n.PROTOCOL, 'iterations', 4)
    rng = np.random.default_rng(44)
    x = rng.normal(size=(3000, 5)); x[::10, 1] = np.nan
    y = (x[:, 0] > 0).astype(int); times = np.arange(len(y))*300
    cfg = n.models()[0]
    with threadpool_limits(limits=1):
        first, ids = n.train(x, y, times, cfg, n.PROTOCOL['final_split'])
        y[ids] = 1-y[ids]
        second, _ = n.train(x, y, times, cfg, n.PROTOCOL['final_split'])
        assert first['thresholds'] == second['thresholds']
        np.testing.assert_array_equal(n.predict(first, x[ids]), n.predict(second, x[ids]))
    assert np.isnan(x[0, 1])


def test_search_space_fixed_and_unique():
    assert n.models() == n.models() and n.policies() == n.policies()
    assert len({n.digest(c) for c in n.models()}) == 36
    assert len({n.digest(c) for c in n.policies()}) == 48


def test_no_candidate_on_negative_or_tiny_sample():
    good = dict(trades=31, sum_net_return_pct=1., mean_net_bps=2.)
    assert n.rank({'folds': [good, good]})[0]
    assert not n.rank({'folds': [good, {**good, 'trades': 3}]})[0]
    assert not n.rank({'folds': [good, {**good, 'sum_net_return_pct': -1.}]})[0]


def test_atomic_checkpoint_and_complete_resume(tmp_path, monkeypatch):
    n.write(tmp_path/'summary.json', {'finished': True})
    monkeypatch.setattr(n, 'prepare', lambda _: pytest.fail('completed experiment recomputed'))
    n.worker(tmp_path, 0)
    assert n.read(tmp_path/'summary.json') == {'finished': True}


def test_partial_resume_freezes_before_final_evaluation(tmp_path, monkeypatch):
    times = np.arange(2000)*300.
    x = np.ones((len(times), 1)); labels = {2: np.arange(len(times)) % 2}
    data = (None, times, x, labels, None, None, None, ['f_test'])
    monkeypatch.setattr(n, 'prepare', lambda _: data)
    monkeypatch.setattr(n, 'models', lambda: [dict(hours=2)])
    monkeypatch.setattr(n, 'policies', lambda: [dict(quantile=.5), dict(quantile=.9)])
    calls = []
    def training(x, y, times, cfg, boundaries):
        calls.append(boundaries)
        return {'thresholds': {'.5': .5, '0.5': .5, '0.9': .9}}, n.split(times, boundaries)[2]
    monkeypatch.setattr(n, 'train', training)
    monkeypatch.setattr(n, 'predict', lambda bundle, x: np.full(len(x), .95))
    positive = dict(trades=35, wins=20, win_rate=20/35, sum_net_return_pct=2., mean_net_bps=5.,
                    profit_factor=1.2, closed_trade_drawdown_pct=1.)
    def replay(data, ids, probability, threshold, policy, hours):
        if ids[0] == 1600:
            assert (tmp_path/'selection.json').exists()
            assert (tmp_path/'freeze.json').exists()
        return positive, []
    monkeypatch.setattr(n, 'replay', replay)
    original_status = n.status
    def pause_after_first(folder, phase, **kwargs):
        original_status(folder, phase, **kwargs)
        if phase == 'SEARCH':
            (folder/'STOP').touch()
    monkeypatch.setattr(n, 'status', pause_after_first)
    n.worker(tmp_path, float('inf'))
    assert len(calls) == 2 and not (tmp_path/'selection.json').exists()
    (tmp_path/'STOP').unlink()
    monkeypatch.setattr(n, 'status', original_status)
    n.worker(tmp_path, float('inf'))
    assert len(calls) == 3 and calls[-1] == n.PROTOCOL['final_split']
    assert n.read(tmp_path/'summary.json')['test']['trades'] == 35
    n.worker(tmp_path, float('inf'))
    assert len(calls) == 3


def test_supervisor_enforces_wall_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(n, 'HOME', tmp_path)
    clock = iter(range(0, 100, 2))
    monkeypatch.setattr(n.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(n.time, 'sleep', lambda _: None)
    class Child:
        returncode = None
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -15
        def wait(self, timeout): return self.returncode
    child = Child()
    monkeypatch.setattr(n.subprocess, 'Popen', lambda *a, **k: child)
    n.supervise(.001, tmp_path/'run')
    assert child.returncode == -15
    assert n.read(tmp_path/'run/status.json')['phase'] == 'TIME_LIMIT'
    assert n.read(tmp_path/'run/budget.json')['used_seconds'] >= 3.6
