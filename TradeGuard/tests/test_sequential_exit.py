"""Causal, repeated-decision targets for the isolated exit research candidate."""
import copy

import numpy as np
import pytest

from backend.multi_market import sequential_exit as m
from backend.multi_market.config import Settings
from backend.multi_market.experience import new_episode
from backend.multi_market.exit_learning import ExitPolicy, branch, state_vector


class Teacher:
    def __init__(self, action='CLOSE'):
        self.action = action
        self.seen = []

    def decide(self, features, position, price, now, atr, *, research=False):
        assert research is True
        self.seen.append(dict(t=now, features=copy.deepcopy(features),
                              position=copy.deepcopy(position), price=price, atr=atr))
        return None if self.action is None else dict(action=self.action)


def test_repeated_reference_branches_are_independent_and_match_single_rollouts():
    parts = fixture(fee=0, slippage=0)
    parts[0][11, 3] = 98.5  # Only the PROTECT stop should be reached.
    p = parts[4]
    results = m.rollouts(market(parts), [p]*len(m.ACTIONS), 10, Teacher('KEEP'), first_actions=m.ACTIONS)
    separate = [m.rollout(market(parts), p, 10, Teacher('KEEP'), first_action=a) for a in m.ACTIONS]
    assert [r['reward'] for r in results] == [r['reward'] for r in separate]
    assert results[0]['reward'] == 0 and results[1]['reward'] == -.5
    assert p['stop'] == 98 and p['target'] == 104
    labelled = m.episode_labels(market(parts), 0, 'LONG', Settings(max_hold_hours=.5, fee=0, slippage=0), Teacher('KEEP'))
    assert labelled['states'][0]['y'] == [0., -.5, 0., 0.]


def fixture(side='LONG', **settings):
    minutes = np.zeros((60, 8), dtype=float)
    minutes[:, 0] = np.arange(60) * 60
    minutes[:, 1:5] = 100
    times = np.arange(5, 60, 5, dtype=float) * 60
    names = ['f_5m_atr_fraction', 'marker', 'historical_cvd']
    x = np.column_stack([np.full(len(times), .01),
                         np.arange(len(times), dtype=float) + 1,
                         np.full(len(times), np.nan)])
    config = Settings(max_hold_hours=.5, **settings)
    features = dict(zip(names, x[0]))
    position = new_episode('TESTUSDT', side, 100., 100., 1., 300., config, features)
    return minutes, times, x, names, position


def market(parts):
    return m.MarketPath(*parts[:4])


@pytest.mark.parametrize('side,d', [('LONG', 1), ('SHORT', -1)])
def test_repeated_decisions_replace_committed_continuation_with_costs(side, d):
    parts = fixture(side)
    minutes, times, x, names, position = parts
    minutes[15, 1:5] = 100 + d * .5
    teacher = Teacher()
    result = m.rollout(market(parts), position, 10, teacher, first_action='KEEP', collect=True)

    # KEEP acts once at 600; the frozen policy may reconsider at the next closed 5m.
    assert [s['t'] for s in teacher.seen] == [900]
    assert result['closed'] == 900 and result['reason'] == 'LEARNED_EXIT'
    c = position['config']
    exit_price = (100 + d * .5) * (1 - d * c['slippage'])
    expected = (d * (exit_price - position['entry']) -
                (position['entry'] + exit_price) * c['fee']) / position['risk']
    assert result['reward'] == pytest.approx(expected)

    # The old target assumes KEEP forever after its first action; it gives a different outcome.
    committed = branch(position, 'KEEP', 100, 1, minutes[10:35], np.ones(25))
    assert result['reward'] != pytest.approx(committed)


def test_model_only_sees_closed_features_and_feature_own_price_for_atr():
    parts = fixture()
    minutes, times, x, names, position = parts
    minutes[9, 4] = 101       # last closed minute, available at 600
    minutes[10, 1] = 100.5   # current minute open, not its future close
    minutes[10, 4] = 150     # must not scale the ATR seen at 600
    teacher = Teacher()
    result = m.rollout(market(parts), position, 5, teacher, collect=True)
    seen = teacher.seen[0]
    assert seen['t'] == 600
    assert seen['features']['marker'] == 2
    assert seen['price'] == 100.5 and seen['atr'] == pytest.approx(1.01)
    state = result['states'][0]
    assert state['t'] == state['feature_t'] == 600
    assert state['index'] == 10
    np.testing.assert_equal(state['x'], state_vector(seen['features'], names,
                                                   state['position'], 100.5, 600, 1.01))


def test_future_path_changes_reward_not_entry_state_or_first_policy_input():
    parts = fixture()
    first_teacher = Teacher('KEEP')
    a = m.rollout(market(parts), parts[4], 5, first_teacher, collect=True)
    changed = copy.deepcopy(parts)
    changed[0][11:, 1:5] = 95
    # Later feature rows may also change; they cannot enter the first decision.
    changed[2][changed[1] > 600, 1] = 999
    second_teacher = Teacher('KEEP')
    b = m.rollout(market(changed), changed[4], 5, second_teacher, collect=True)
    assert a['reward'] != b['reward']
    np.testing.assert_equal(a['states'][0]['x'], b['states'][0]['x'])
    assert first_teacher.seen[0]['t'] == second_teacher.seen[0]['t'] == 600
    for key in ('marker', 'f_5m_atr_fraction'):
        assert first_teacher.seen[0]['features'][key] == second_teacher.seen[0]['features'][key]


def test_rollout_does_not_mutate_input_position_or_market_and_is_deterministic():
    parts = fixture()
    path = market(parts)
    original_position = copy.deepcopy(parts[4])
    original_minutes, original_x = parts[0].copy(), parts[2].copy()
    a = m.rollout(path, parts[4], 5, Teacher('RIDE'), collect=True)
    b = m.rollout(path, parts[4], 5, Teacher('RIDE'), collect=True)
    assert parts[4]['stop'] == original_position['stop']
    assert parts[4]['target'] == original_position['target']
    assert 'dynamic_trail_atr' not in parts[4]
    assert parts[4]['config'] == original_position['config']
    np.testing.assert_equal(parts[0], original_minutes)
    np.testing.assert_equal(parts[2], original_x)
    assert (a['reward'], a['closed'], a['reason'], a['actions']) == (
        b['reward'], b['closed'], b['reason'], b['actions'])
    assert len(a['states']) == len(b['states'])
    for left, right in zip(a['states'], b['states']):
        np.testing.assert_equal(left['x'], right['x'])


@pytest.mark.parametrize('side,d', [('LONG', 1), ('SHORT', -1)])
@pytest.mark.parametrize('barrier', ['STOP', 'TARGET'])
def test_existing_barrier_at_decision_open_precedes_any_action(side, d, barrier):
    parts = fixture(side)
    p = parts[4]
    price = p['stop'] - d if barrier == 'STOP' else p['target'] + d
    parts[0][10, 1:5] = price
    teacher = Teacher('RIDE')
    result = m.rollout(market(parts), p, 5, teacher, collect=True)
    assert result['reason'] == barrier
    assert result['closed'] == 600
    assert not teacher.seen and not result['states']


def test_expiry_at_decision_boundary_precedes_teacher():
    parts = fixture()
    parts[4]['config']['max_hold_hours'] = 5 / 60
    teacher = Teacher('CLOSE')
    result = m.rollout(market(parts), parts[4], 5, teacher)
    assert result['reason'] == 'TIME' and result['closed'] == 600
    assert not teacher.seen


@pytest.mark.parametrize('corruption', ['short', 'gap'])
def test_complete_original_horizon_required_even_if_teacher_would_close_early(corruption):
    parts = list(fixture())
    if corruption == 'short':
        parts[0] = parts[0][:20]
    else:
        parts[0] = np.delete(parts[0], 20, axis=0)
    teacher = Teacher('CLOSE')
    with pytest.raises(m.IncompletePath):
        m.rollout(market(parts), parts[4], 5, teacher)
    assert not teacher.seen


def test_missing_extended_evidence_is_not_zero_filled():
    parts = fixture()
    path = market(parts)
    features, atr, feature_t = path.context(10)
    assert np.isnan(features['historical_cvd']) and feature_t == 600
    assert atr == pytest.approx(1.)
    teacher = Teacher('CLOSE')
    result = m.rollout(path, parts[4], 5, teacher, collect=True)
    assert np.isnan(result['states'][0]['x'][2])
    assert np.isnan(teacher.seen[0]['features']['historical_cvd'])


def test_missing_teacher_decision_never_silently_uses_committed_keep():
    parts = fixture()
    with pytest.raises(m.UnsupportedDecision):
        m.rollout(market(parts), parts[4], 5, Teacher(None))


@pytest.mark.parametrize('column', ['minutes', 'features'])
def test_duplicate_or_reversed_timestamps_are_rejected(column):
    parts = fixture()
    if column == 'minutes':
        parts[0][11, 0] = parts[0][10, 0]
    else:
        parts[1][2] = parts[1][1]
    with pytest.raises(ValueError):
        market(parts)


@pytest.mark.parametrize('missing', ['atr', 'closed_feature'])
def test_unavailable_atr_or_missing_closed_candle_cannot_be_used(missing):
    parts = list(fixture())
    if missing == 'atr':
        parts[2][1, 0] = np.nan
    else:
        parts[1] = np.delete(parts[1], 1)
        parts[2] = np.delete(parts[2], 1, axis=0)
    with pytest.raises(m.IncompletePath):
        market(parts).context(10)


class ConstantHead:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


def test_batched_predictor_matches_live_policy_argmax_including_ties_and_missingness():
    parts = fixture()
    features, atr, _ = market(parts).context(10)
    # Insertion order matters when actions tie, including a tie with CLOSE=0.
    bundle = dict(names=parts[3], meta=dict(active=True, created=1), models={
        'RIDE': ConstantHead(0), 'PROTECT': ConstantHead(-1),
        'KEEP': ConstantHead(0), 'EXTEND': ConstantHead(-2)})
    live = ExitPolicy()
    live.bundle = bundle
    batched = m.BatchedPolicy(bundle)
    short = fixture('SHORT')[4]
    positions = [parts[4], short]
    expected = [live.decide(features, p, 100, 600, atr, research=True)['action']
                for p in positions]
    assert expected == ['RIDE', 'RIDE']
    assert [r['action'] for r in batched.decide_many(features, positions, 100, 600, atr)] == expected
    for head in bundle['models'].values():
        head.value = -1
    assert [r['action'] for r in batched.decide_many(features, positions, 100, 600, atr)] == ['CLOSE', 'CLOSE']


def test_branch_batch_matches_separate_rollouts_without_cross_branch_mutation():
    parts = fixture()
    actions = ['KEEP', 'PROTECT', 'EXTEND', 'RIDE', 'CLOSE']
    batched = m.rollouts(market(parts), [parts[4]] * len(actions), 10, Teacher(),
                        first_actions=actions)
    separate = [m.rollout(market(parts), parts[4], 10, Teacher(), first_action=a)
                for a in actions]
    assert batched == separate


def test_forced_action_cannot_be_applied_before_first_eligible_decision():
    parts = fixture()
    with pytest.raises(ValueError, match='Forced action'):
        m.rollout(market(parts), parts[4], 5, Teacher(), first_action='RIDE')


@pytest.mark.parametrize('atr,reason', [(1e-9, 'ATR below modelled costs'), (5., 'Stop beyond max_stop_pct')])
def test_entries_the_scanner_would_skip_give_no_labels(atr, reason):
    # ATR near 0 put the stop on the entry price: one label reached -77896 R and broke model comparison.
    config = Settings(max_hold_hours=.5)
    m.check_tradable(100., 1., config)
    with pytest.raises(m.IncompletePath, match=reason):
        m.check_tradable(100., atr, config)
