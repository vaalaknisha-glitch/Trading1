from copy import deepcopy
import json
from datetime import timedelta
from pathlib import Path
import socket
import sqlite3
import pytest
from backend.market.models import utc_datetime
from backend.strategy_lab.models import StrategyDefinition
from backend.strategy_lab.search_space import generate, strategy_hash, SL, TP, RSI, ADX, VOLUME, ATR, WIDTH, SPACE
from backend.strategy_lab.validation.protocol import (RANGES, validation_flags, survivor, make_neighbors,
                                                      robustness, stability, combined)
from backend.strategy_lab.validation import run as runner


def result(expectancy=.1, pf=1.2, trades=40):
    return {'scenarios': {s: dict(net_expectancy_R=expectancy, profit_factor_net=pf, trades=trades)
                         for s in runner.SCENARIOS}}


def test_exact_frozen_shortlist_and_fingerprint():
    rows, meta = runner.load_source()
    assert len(rows) == 50
    assert meta['search_fingerprint'] == '29d309e647815530380a1b0f5aeb09f3da6e199944606490d79fd3b26650f179'
    assert meta['shortlist_sha256'] == 'f6598c47106f13b05c25864f7a4388341549c1f25042cb9b0ff7b617f6d8046e'
    assert all(strategy_hash(StrategyDefinition.model_validate(r['strategy'])) == r['hash'] for r in rows)


@pytest.mark.parametrize('trades,expectancy,pf,expected', [
    (30, .1, 1.2, True), (29, .1, 1.2, False), (30, 0, 1.2, False),
    (30, -.1, 1.2, False), (30, .1, 1, False), (30, .1, None, False)])
def test_survivor_rules(trades, expectancy, pf, expected):
    r = result(expectancy, pf, trades)
    assert survivor(result(), r) == expected
    assert survivor(result(), r) == survivor(result(), deepcopy(r))
    assert not survivor(result(-.1), r)


def test_taker_not_gate():
    a, b = result(), result()
    b['scenarios']['E_TAKER_STRESS']['net_expectancy_R'] = -10
    assert survivor(a, b)
    assert not validation_flags(b)['VALIDATION_TAKER_SURVIVES']


def test_one_factor_neighbors_inside_original_space_and_no_mutation():
    candidates = generate(100)[0]
    for s in candidates:
        before = s.model_dump_json()
        for v in make_neighbors(s):
            neighbor = StrategyDefinition.model_validate(v['strategy'])
            assert neighbor.id == strategy_hash(neighbor) and neighbor.id != s.id
            restored = neighbor.model_dump(mode='json')
            path = v['change']['path']; target = restored
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = v['change']['before']
            restored['id'], restored['name'] = s.id, s.name
            assert StrategyDefinition.model_validate(restored) == s
            assert neighbor.stop_loss_percent in SL and neighbor.take_profit_percent in TP
            for c in neighbor.conditions:
                if c.indicator == 'EMA':
                    assert (c.parameters['period'], c.right_source.parameters['period']) in SPACE['ema_pairs']
                grid = {'RSI': RSI[s.direction], 'ADX': ADX, 'VOLUME_SPIKE': VOLUME,
                        'ATR_PERCENT': ATR, 'BOLLINGER_BAND_WIDTH': WIDTH}.get(c.indicator)
                if grid and c.value is not None:
                    assert c.value in grid
        assert s.model_dump_json() == before


@pytest.mark.parametrize('count,label', [(0, 'FRAGILE'), (3, 'FRAGILE'), (4, 'MIXED'), (6, 'MIXED'), (7, 'ROBUST'), (10, 'ROBUST')])
def test_robustness_ratio_and_boundaries(count, label):
    pairs = [dict(TRAIN=result(.1), VALIDATION=result(.2 if i < count else -.2)) for i in range(10)]
    r = robustness(pairs)
    assert r['both_positive'] == count
    assert r['parameter_survival_ratio'] == count/10
    assert r['label'] == label
    assert r['TRAIN']['median_expectancy_R'] == .1


def test_undefined_not_zero():
    r = robustness([dict(TRAIN=result(None), VALIDATION=result(.1))])
    assert r['TRAIN']['worst_expectancy_R'] is None
    assert r['TRAIN']['undefined'] == 1
    assert r['parameter_survival_ratio'] == 0


def test_three_period_flags_keep_negative_oos_visible():
    periods = {p: result() for p in RANGES}
    assert stability(periods, 'ROBUST')['3_PERIOD_MAKER_POSITIVE']
    assert stability(periods, 'ROBUST')['3_PERIOD_TAKER_POSITIVE']
    periods['FINAL_TEST']['scenarios']['E_TAKER_STRESS']['net_expectancy_R'] = -.1
    assert stability(periods, 'ROBUST')['3_PERIOD_MAKER_POSITIVE']
    assert not stability(periods, 'ROBUST')['3_PERIOD_TAKER_POSITIVE']
    periods['FINAL_TEST']['scenarios']['C_MAKER_STRESS']['net_expectancy_R'] = -.01
    assert not stability(periods, 'ROBUST')['3_PERIOD_MAKER_POSITIVE']


def test_combined_chronological_drawdown_and_streak():
    def trade(day, exit_price):
        return dict(entry=100, exit_price=exit_price, risk=1, direction='LONG',
                    entry_at=f'2026-01-{day:02d}T00:00:00+00:00', exit_at=f'2026-01-{day:02d}T00:01:00+00:00',
                    duration_seconds=60, exit_reason='TP' if exit_price > 100 else 'STOP')
    first, second = [trade(1, 102), trade(2, 99)], [trade(3, 99), trade(4, 102)]
    result_ = combined(list(reversed(second+first)))
    expected = combined(first+second)
    assert result_ == expected
    m = result_['C_MAKER_STRESS']
    assert m['trades'] == 4 and m['max_consecutive_losses'] == 2
    assert m['max_drawdown_R'] > 2
    assert m['net_total_R'] == pytest.approx(2-m['fees_total_R']-m['slippage_total_R'])


def test_final_gate_required_and_tamper_rejected(tmp_path):
    with pytest.raises(ValueError, match='forbidden'):
        runner.assert_final_gate(tmp_path)
    p = tmp_path/'survivors.json'; p.write_text('original')
    (tmp_path/'pre_final_freeze.json').write_text(json.dumps({'files': {'survivors.json': runner.file_hash(p)}}))
    runner.assert_final_gate(tmp_path)
    p.write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        runner.assert_final_gate(tmp_path)


def test_phase_order_resume_original_only_and_isolation(tmp_path, monkeypatch):
    active_root = [tmp_path/'resumed']
    calls = []
    class FakeEngine:
        def __init__(self, data):
            self.period = data['period']
        def evaluate(self, s, start, end, **kwargs):
            if self.period == 'FINAL_TEST':
                runner.assert_final_gate(active_root[0])
            calls.append((s.id, self.period))
            start = utc_datetime(start)
            trades = []
            for i in range(40):
                risk = s.stop_loss_percent
                direction = 1 if s.direction == 'LONG' else -1
                value = 2 if i < 30 else -1
                trades.append(dict(entry=100, exit_price=100+direction*value*risk, risk=risk,
                    direction=s.direction, entry_at=(start+timedelta(minutes=2*i)).isoformat(),
                    exit_at=(start+timedelta(minutes=2*i+1)).isoformat(), duration_seconds=60,
                    exit_reason='TP' if value > 0 else 'STOP'))
            return dict(closed_trades=trades, signals=list(range(40)), open_position=None, pending_signal=None)
    originals = generate(2)[0]
    rows = [dict(hash=s.id, strategy=s.model_dump(mode='json'),
                 result=runner.evaluate(FakeEngine({'period': 'TRAIN'}), s, 'TRAIN')['result']) for s in originals]
    calls.clear()
    monkeypatch.setattr(runner, 'load_source', lambda: (deepcopy(rows), {'train_data_sha256': 'fixture'}))
    monkeypatch.setattr(runner, 'load_period', lambda p: ({'period': p}, {'data_sha256': 'fixture'}))
    monkeypatch.setattr(runner, 'ExperimentEvaluator', FakeEngine)
    def forbidden(*args, **kwargs):
        raise AssertionError('No network or private database access')
    monkeypatch.setattr(socket, 'socket', forbidden)
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    before = deepcopy(rows)
    paused = runner.run(root=active_root[0], stop_after=1)
    assert paused['status'] == 'PAUSED'
    assert not (active_root[0]/'pre_final_freeze.json').exists()
    finished = runner.run(root=active_root[0], resume=True)
    assert finished['final_evaluated'] == 2
    assert len(calls) == len(set(calls))
    assert {h for h, p in calls if p == 'FINAL_TEST'} == {s.id for s in originals}
    resumed = runner.run(root=active_root[0], resume=True)
    assert resumed['new_evaluations'] == 0
    assert rows == before
    first_root = active_root[0]; active_root[0] = tmp_path/'clean'
    runner.run(root=active_root[0])
    for name in ('validation_results.jsonl', 'survivors.json', 'neighbor_results.jsonl', 'robustness.json',
                 'pre_final_freeze.json', 'final_test_results.jsonl', 'three_period_summary.json'):
        assert (first_root/name).read_bytes() == (active_root[0]/name).read_bytes()
