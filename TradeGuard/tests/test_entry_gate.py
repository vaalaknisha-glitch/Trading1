import json

import numpy as np
import pytest

from backend.multi_market import entry_gate as gate
from backend.multi_market.config import Settings
from backend.multi_market.store import Store, dump


class Predictions:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, x):
        return np.tile(self.values, len(x)//2) if self.values.shape == (2,) else self.values.ravel()


def audit():
    times = np.repeat(np.arange(8)*21600., 20)
    return gate.Audit(
        np.zeros((320, 2)), np.tile([.5, -.3], (160, 1)), times,
        [('S'+str(i % 20), t) for i, t in enumerate(times)],
        200000., 21600., {})


def test_positive_selected_net_returns_and_paired_improvement_pass_deterministically():
    data = audit()
    first = gate.evaluate(Predictions([.2, -.1]), Predictions([-.1, .2]), data)
    assert first == gate.evaluate(Predictions([.2, -.1]), Predictions([-.1, .2]), data)
    assert first['passed'] and first['selected_entries'] == 160
    assert first['selected_mean_net_r'] == pytest.approx(.5)
    assert first['paired_improvement_r_per_opportunity'] == pytest.approx(.8)
    assert first['selected_net_r_lower_bound'] > 0
    assert first['paired_improvement_lower_bound'] > 0
    assert first['by_side']['SHORT']['selected'] == 0


def test_only_chosen_side_counts_not_profitable_sum_of_long_and_short():
    result = gate.evaluate(Predictions([.1, .2]), None, audit())
    assert not result['passed']
    assert result['selected_mean_net_r'] == pytest.approx(-.3)
    assert 'NONPOSITIVE_SELECTED_NET_R' in result['reasons']


def test_incumbent_compared_on_same_opportunities_including_skips():
    candidate = np.tile([.2, -.1], (160, 1))
    candidate[::2] = [-.1, -.1]
    result = gate.evaluate(Predictions(candidate), Predictions([.2, -.1]), audit())
    assert result['selected_entries'] == 80
    assert result['selected_mean_net_r'] == .5
    assert result['mean_r_per_opportunity'] == .25
    assert result['incumbent_mean_r_per_opportunity'] == .5
    assert not result['passed']
    assert 'NO_IMPROVEMENT_OVER_INCUMBENT' in result['reasons']


def test_identical_candidate_cannot_replace_incumbent():
    result = gate.evaluate(Predictions([.1, -.1]), Predictions([.1, -.1]), audit())
    assert not result['passed']
    assert result['paired_improvement_lower_bound'] == 0


def test_low_or_time_concentrated_selection_does_not_pass():
    values = np.full((160, 2), -.1)
    values[:20, 0] = .1
    result = gate.evaluate(Predictions(values), None, audit())
    assert not result['passed']
    assert 'TOO_FEW_SELECTED_ENTRIES' in result['reasons']
    assert 'TOO_FEW_SELECTED_TIME_BLOCKS' in result['reasons']


def test_simultaneous_symbols_are_not_independent_time_blocks():
    data = audit()
    data.signal_times[:] = 0
    result = gate.evaluate(Predictions([.1, -.1]), None, data)
    assert not result['passed'] and result['state'] == 'COLLECTING_FRESH_AUDIT'
    assert result['support']['time_blocks'] == 1


def test_positive_average_cannot_hide_negative_later_half():
    data = audit()
    data.rewards[:80, 0] = 2
    data.rewards[80:, 0] = -.1
    result = gate.evaluate(Predictions([.1, -.1]), None, data)
    assert result['selected_mean_net_r'] > 0
    assert not result['passed']
    assert 'NOT_POSITIVE_IN_BOTH_TIME_HALVES' in result['reasons']


def test_no_selected_entries_are_not_missing_outcomes_filled_with_zero():
    result = gate.evaluate(Predictions([0, -1]), None, audit())
    assert result['selected_entries'] == 0
    assert result['selected_mean_net_r'] is None
    assert result['selected_net_r_lower_bound'] is None
    assert result['mean_r_per_opportunity'] == 0  # actual skip decision
    assert not result['passed']


@pytest.mark.parametrize('values', [[float('nan'), .1], [.1, float('inf')]])
def test_nonfinite_predictions_rejected(values):
    assert gate.evaluate(Predictions(values), None, audit())['reasons'] == ['NONFINITE_PREDICTION']


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path/'audit.sqlite')
    s.db.execute('CREATE TABLE policy_episodes(id TEXT PRIMARY KEY,symbol TEXT,opened REAL,closed REAL,quality TEXT,body TEXT,reward REAL)')
    s.db.commit()
    yield s
    s.db.close()


def insert_pair(store, **changes):
    for side in ('LONG', 'SHORT'):
        row = dict(symbol='X', opened=18001., closed=18002., quality='OBSERVED_QUOTES', reward=.5)
        body = dict(feature_timestamp=18000., side=side, config=Settings().model_dump(), entry_vector=[None, 2])
        body.update(changes.get('body', {}))
        row.update({k: v for k, v in changes.items() if k != 'body'})
        with store.db:
            store.db.execute('INSERT INTO policy_episodes VALUES (?,?,?,?,?,?,?)',
                (side, row['symbol'], row['opened'], row['closed'], row['quality'], dump(body), row['reward']))


def test_prepare_keeps_missing_features_and_uses_only_complete_mature_scheduled_pairs(store):
    # Scheduled observations can also be actual entries: this flag must not exclude them.
    insert_pair(store, body={'sampled_on_actual_entry': True})
    result = gate.prepare(store, Settings(), ['a', 'b'], 0, 40000)
    assert result.keys == [('X', 18000.)]
    assert np.isnan(result.x[:, 0]).all()
    assert result.rewards.tolist() == [[.5, .5]]
    store.db.execute("DELETE FROM policy_episodes WHERE id='SHORT'")
    result = gate.prepare(store, Settings(), ['a', 'b'], 0, 40000)
    assert result.keys == [] and result.rewards.shape == (0, 2)
    assert result.excluded['incomplete_or_duplicate_pair'] == 1


@pytest.mark.parametrize('changes,after,asof,reason', [
    ({'quality': 'GAPPED'}, 0, 40000, 'gapped_or_unmatured'),
    ({'closed': None}, 0, 40000, 'gapped_or_unmatured'),
    ({}, 0, 19000, 'gapped_or_unmatured'),  # even an early close needs a mature full horizon
    ({'closed': 40001}, 0, 40000, 'gapped_or_unmatured'),
    ({'body': {'feature_timestamp': 17700}}, 0, 40000, 'not_fresh_scheduled_observation'),
    ({'opened': 18100}, 0, 40000, 'not_fresh_scheduled_observation'),
    ({}, 18000, 40000, 'not_fresh_scheduled_observation'),
    ({'body': {'config': {**Settings().model_dump(), 'fee': .002}}}, 0, 40000, 'different_outcome_contract'),
    ({'reward': None}, 0, 40000, 'missing_outcome'),
    ({'body': {'entry_vector': [1]}}, 0, 40000, 'feature_schema'),
])
def test_prepare_excludes_invalid_evidence(store, changes, after, asof, reason):
    insert_pair(store, **changes)
    result = gate.prepare(store, Settings(), ['a', 'b'], after, asof)
    assert result.keys == [] and result.excluded[reason] == 2


def test_duplicate_side_invalidates_whole_pair(store):
    insert_pair(store)
    store.db.execute("INSERT INTO policy_episodes SELECT 'duplicate',symbol,opened,closed,quality,body,reward FROM policy_episodes WHERE id='LONG'")
    result = gate.prepare(store, Settings(), ['a', 'b'], 0, 40000)
    assert result.keys == [] and result.excluded['incomplete_or_duplicate_pair'] == 1


def test_watermark_stays_fixed_while_collecting_then_consumes_even_rejection(store):
    state = gate.initialize(store, {'meta': {'last_attempt_at': 100}}, 200)
    assert state['after'] == 200
    assert gate.initialize(store, {'meta': {'last_attempt_at': 1000}}, 2000) == state
    attempt = dict(metrics={'passed': False})
    data = audit()
    gate.consume(store, state, data, attempt)
    assert store.get('entry_gate_state')['after'] == data.asof
    assert store.get('entry_gate_last_attempt') == attempt
    assert json.loads(store.db.execute("SELECT body FROM events WHERE kind='ENTRY_MODEL_AUDIT'").fetchone()[0]) == attempt


def test_watermark_and_audit_evidence_persist_atomically(store):
    state = gate.initialize(store, {}, 200)
    store.db.execute("CREATE TRIGGER fail_event BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT, 'test'); END")
    with pytest.raises(Exception, match='test'):
        gate.consume(store, state, audit(), {'passed': False})
    assert store.get('entry_gate_state') == state
    assert store.get('entry_gate_last_attempt') is None


def test_changed_rules_cannot_reuse_existing_audit(store, monkeypatch):
    gate.initialize(store, {}, 200)
    monkeypatch.setitem(gate.RULES, 'min_selected', 5)
    with pytest.raises(ValueError, match='contract changed'):
        gate.initialize(store, {}, 300)
