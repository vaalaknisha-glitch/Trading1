import copy
import numpy as np
import pytest
from backend.ada_bot.evolution import features, space, simulator, runner
from backend.ada_bot.night_search import digest, read, write
from tests.test_volume_learning import sample


def genome():
    return dict(entry=[[dict(feature='f_5m_test', op='GT', value=.5)]], exit=[], stop_kind='ATR',
        stop_atr=5., stop_percent=5., target_kind='NONE', target_value=2., trail_kind='NONE', trail_atr=2.,
        activation_r=1., breakeven_r=None, max_minutes=None, cooldown_minutes=0)


def data_fixture(n=1200):
    minute = np.arange(n*5)*60.+86400
    minutes = np.column_stack([minute, np.ones((len(minute), 4)), np.ones((len(minute), 3))])
    times = minute[::5]
    x = np.column_stack([np.full(n, .01), np.full(n, 4.), np.zeros(n), np.r_[1., np.zeros(n-1)]])
    names = ['f_5m_atr_fraction', 'f_5m_confirmed_low_distance_atr', 'f_5m_ema20_distance_atr', 'f_5m_test']
    return dict(minutes=minutes, times=times, x=x, closes=np.ones(n)), names


def test_no_six_hour_cap_and_open_loss_is_marked():
    data, names = data_fixture()
    data['minutes'][-1, 3:5] = .98
    result = simulator.evaluate(data, names, genome(), 0, len(data['times']))
    assert result['closed_trades'] == 0
    assert result['open_position']['duration_hours'] > 6
    assert result['marked_net_pct'] < -2
    assert result['mark_drawdown_pct'] > 2
    assert result['max_hold_hours'] > 6


def test_stop_target_ambiguity_conservative_and_fees():
    data, names = data_fixture(100)
    g = genome(); g.update(stop_atr=1., target_kind='R', target_value=1.)
    data['minutes'][10, 2:4] = [1.03, .97]
    result, trades = simulator.evaluate(data, names, g, 0, 100, True)
    assert result['closed_trades'] == 1
    assert trades[0]['reason'] == 'STOP_AMBIGUOUS' and trades[0]['net_return'] < -.01
    assert result['marked_net_pct'] == pytest.approx(trades[0]['net_return']*100)


def test_optional_time_exit_not_mandatory():
    data, names = data_fixture(100)
    g = genome(); g['max_minutes'] = 30
    result, trades = simulator.evaluate(data, names, g, 0, 100, True)
    assert trades[0]['duration_hours'] == .5 and trades[0]['reason'] == 'TIME'
    buy = 1.0001*1.0002; sell = .9999*.9998
    assert trades[0]['net_return'] == pytest.approx(sell/buy-1-.0005*(1+sell/buy))


def test_adx_context_and_missing_do_not_pass_filter():
    names = ['f_5m_rsi', 'f_5m_adx']
    x = np.array([[15., 60.], [15., 20.], [15., np.nan], [50., 20.]])
    rule = [[dict(feature=names[0], op='LT', value=20.), dict(feature=names[1], op='LT', value=30.)]]
    assert space.rule_mask(x, names, rule).tolist() == [False, True, False, False]


def test_thresholds_never_read_final_rows():
    x = np.arange(200., dtype=float).reshape(-1, 1)
    first = space.thresholds(x, ['f_5m_test'], 120)
    x[120:] = 1e10
    assert first == space.thresholds(x, ['f_5m_test'], 120)


def test_feature_causality_and_no_future_pivots():
    a = sample(4000)
    times, x, names, _ = features.build(a)
    b = a.copy(); b[3000:, 1:5] *= 1.2; b[3000:, 7] = 90
    tt, xx, nn, _ = features.build(b)
    assert names == nn and len(names) == 243 and len(set(names)) == 243
    assert all(n.startswith('f_') and not n.startswith('o_') for n in names)
    np.testing.assert_allclose(x[times <= a[3000, 0]], xx[tt <= b[3000, 0]], equal_nan=True)
    hour_start = a[3000, 0]//3600*3600
    cols = [j for j, name in enumerate(names) if name.startswith('f_1h_')]
    rows = np.flatnonzero((times >= hour_start) & (times < hour_start+3600))
    np.testing.assert_allclose(x[np.ix_(rows, cols)], xx[np.ix_(rows, cols)], equal_nan=True)


def test_genome_determinism_canonicalization_and_no_fixed_length_cap():
    levels = {'f_5m_rsi': [10., 15., 30., 50.], 'f_5m_adx': [15., 30., 50.]}
    assert space.propose(5, levels, []) == space.propose(5, levels, [])
    g = genome(); g['entry'][0] *= 5
    assert space.canonical(g) == genome()
    candidates = [space.propose(i, levels, []) for i in range(300)]
    assert any(c['max_minutes'] is None for c in candidates)
    assert any(sum(map(len, c['entry'])) > 4 for c in candidates)


def test_checkpoint_transaction_resumes_generation(tmp_path, monkeypatch):
    monkeypatch.setitem(space.SPACE, 'batch', 2)
    db = runner.connect(tmp_path)
    state = runner.get_state(db)
    metric = dict(closed_trades=25, net_bps_per_closed_trade=2., mark_drawdown_pct=1., mean_hold_hours=2., marked_net_pct=1.)
    first = dict(hash='one', genome=genome(), folds=[metric]*4)
    state['next_index'] += 1; runner.commit(db, state, first); db.close()
    db = runner.connect(tmp_path); resumed = runner.get_state(db)
    assert resumed['evaluated'] == 1 and resumed['next_index'] == 1
    resumed['next_index'] += 1; runner.commit(db, resumed, {**first, 'hash': 'two'})
    assert resumed['generation'] == 1 and len(resumed['parents']) == 2
    assert db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0] == 2
    db.close()


def test_final_freezes_before_holdout_and_never_retunes(tmp_path, monkeypatch):
    db = runner.connect(tmp_path); state = runner.get_state(db)
    metric = dict(closed_trades=25, net_bps_per_closed_trade=2., mark_drawdown_pct=1., mean_hold_hours=2., marked_net_pct=1.)
    runner.commit(db, state, dict(hash='winner', genome=genome(), folds=[metric]*4))
    data, names = data_fixture(100)
    calls = []
    def evaluation(data, names, g, first, last, details):
        assert (tmp_path/'frozen.json').exists()
        calls.append((first, last))
        return {**metric, 'marked_net_pct': -1.}, []
    monkeypatch.setattr(runner, 'evaluate', evaluation)
    runner.freeze_and_finish(tmp_path, db, data, {'features': names})
    assert calls == [(80, 100), (0, 100)]
    assert read(tmp_path/'final.json')['verdict'] == 'NO_CONFIRMED_EDGE'
    runner.freeze_and_finish(tmp_path, db, data, {'features': names})
    assert len(calls) == 2
    db.close()
