import json
import math
import socket
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pytest
from backend.market.models import Candle
from backend.strategy_lab.models import Source, Condition
from backend.strategy_lab.evaluator import Evaluator
from backend.strategy_lab.search_cache import ExperimentEvaluator
from backend.strategy_lab.search_space import SearchConfig, generate, strategy_hash, SCENARIOS
from backend.strategy_lab.search_report import stage1_reasons, classify, dominates, pareto, diverse
from backend.strategy_lab.search import run_search, read_journal

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope='module')
def candles():
    data = {}
    for tf, minutes in [('1m', 1), ('5m', 5), ('15m', 15), ('1h', 60)]:
        data[tf] = []
        for i in range(2880//minutes):
            price = 100+5*math.sin(i*.17)+i*.001
            data[tf].append(Candle(symbol='ADAUSDT', interval=str(minutes), timestamp=T+timedelta(minutes=i*minutes),
                open=price, high=price+1, low=price-1, close=price+.2, volume=100+i%13))
    return data


def config(**changes):
    values = dict(experiment_id='test', cache=Path('unused'), train_start=T+timedelta(days=1),
                  train_end=T+timedelta(days=2), reserved_start=T+timedelta(days=3), budget=12,
                  stage1_min_trades=0, stage1_min_expectancy=-100, stage1_max_drawdown=100000)
    return SearchConfig(**(values | changes))


def test_generation_deterministic_unique_balanced():
    first, stats = generate(3000, 90210)
    second, stats2 = generate(3000, 90210)
    assert first == second and stats == stats2
    assert len({s.id for s in first}) == 3000
    assert all(strategy_hash(s) == s.id for s in first)
    assert sum(s.direction == 'LONG' for s in first) == 1500
    assert sum(s.entry_timeframe == '1m' for s in first) == 1500
    assert all(len(s.conditions) <= 4 for s in first)
    assert all((s.entry_timeframe, s.context_timeframe) in [('1m', '5m'), ('1m', '15m'), ('5m', '15m'), ('5m', '1h')] for s in first)


def test_condition_order_and_name_not_identity():
    s = generate(1)[0][0]
    changed = s.model_copy(update={'name': 'different', 'conditions': tuple(reversed(s.conditions))})
    assert strategy_hash(s) == strategy_hash(changed)


@pytest.mark.parametrize('operator', ['GT', 'LT', 'CROSS_UP', 'CROSS_DOWN'])
def test_masks_equal_scalar_and_no_future(candles, operator):
    engine = ExperimentEvaluator(candles)
    c = Condition(indicator='RSI', timeframe='15m', operator=operator,
                  right_source=Source(indicator='RSI', timeframe='5m', shift=1))
    mask = engine.condition_mask(c, '5m')
    expected = [engine.data.matches(c, t) for t in engine.data.closes['5m']]
    assert np.array_equal(mask, expected)
    assert engine.condition_mask(c, '5m') is mask
    assert engine.cache_hits == 1
    prefix = {tf: [v for v in rows if v.timestamp < T+timedelta(days=1)] for tf, rows in candles.items()}
    short = ExperimentEvaluator(prefix)
    assert np.array_equal(short.condition_mask(c, '5m'), mask[:288])


@pytest.mark.parametrize('index', range(4))
def test_same_as_9a_and_all_cost_scenarios(candles, index):
    s = generate(4)[0][index]
    fast, slow = ExperimentEvaluator(candles), Evaluator(candles)
    start, end = T+timedelta(days=1), T+timedelta(days=2)
    assert fast.evaluate(s, start, end) == slow.evaluate(s, start, end)
    all_costs = fast.scenarios(s, start, end)['scenarios']
    for name, costs in SCENARIOS.items():
        assert all_costs[name] == slow.evaluate(s.model_copy(update={'costs': costs}), start, end)['metrics']


def result(trades=100, expectancy=.1, pf=1.2, dd=5):
    m = dict(trades=trades, net_expectancy_R=expectancy, profit_factor_net=pf, max_drawdown_R=dd, wins=60, losses=40)
    return {'scenarios': {name: dict(m) for name in SCENARIOS}}


def row(identifier='a', **kwargs):
    s = generate(1)[0][0].model_dump(mode='json')
    r = result(**kwargs)
    return dict(hash=identifier, strategy=s, result=r, classification=classify(r, config()))


def test_pruning_and_low_sample():
    cfg = config(stage1_min_trades=3, stage1_min_expectancy=-.5, stage1_max_drawdown=100)
    r = result(trades=2, expectancy=-1, dd=101)
    assert stage1_reasons(r, cfg) == ['VERY_LOW_SAMPLE', 'NEGATIVE_EXPECTANCY', 'DRAWDOWN']
    assert stage1_reasons(r, cfg) == stage1_reasons(r, cfg)
    assert classify(r, cfg)['sample_status'] == 'LOW_SAMPLE'
    assert not classify(r, cfg)['frontier_eligible']
    assert stage1_reasons(result(), cfg) == []


def test_pareto_and_diversity():
    a, b, c = row('a'), row('b', expectancy=.05), row('c', dd=1, trades=80)
    assert dominates(a, b) and not dominates(b, a)
    assert not dominates(a, c)
    assert {r['hash'] for r in pareto([a, b, c])} == {'a', 'c'}
    assert len(diverse([a, c])) == 1
    d = row('d'); d['strategy']['direction'] = 'SHORT'
    assert len(diverse([a, c, d])) == 2
    assert pareto([row('low', trades=1)]) == []


def test_survival_labels():
    r = result()
    assert classify(r, config())['cost_survival'] == 'TAKER_SURVIVES'
    r['scenarios']['E_TAKER_STRESS']['net_expectancy_R'] = -.1
    assert classify(r, config())['cost_survival'] == 'MAKER_SURVIVES'
    r['scenarios']['C_MAKER_STRESS']['net_expectancy_R'] = -.1
    assert classify(r, config())['cost_survival'] == 'GROSS_ONLY'


def test_resume_interruption_isolation(tmp_path, candles, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No live/network/database access allowed')
    monkeypatch.setattr(socket, 'socket', forbidden)
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    cfg = config()
    first = run_search(cfg, base=tmp_path/'resume', candles=candles, stop_after=5, progress=False)
    root = Path(first['root'])
    committed = (root/'candidate_results.jsonl').read_bytes()
    with (root/'candidate_results.jsonl').open('ab') as f:
        f.write(b'{"partial":')
    completed = run_search(cfg, base=tmp_path/'resume', candles=candles, resume=True, progress=False)
    assert (root/'candidate_results.jsonl').read_bytes().startswith(committed)
    assert completed['counts']['complete']
    repeated = run_search(cfg, base=tmp_path/'resume', candles=candles, resume=True, progress=False)
    assert repeated['timing']['new_stage_evaluations'] == 0
    clean = run_search(cfg, base=tmp_path/'clean', candles=candles, progress=False)
    for name in ['candidate_results.jsonl', 'frontier.json', 'shortlist.json', 'summary.json']:
        assert (root/name).read_bytes() == (Path(clean['root'])/name).read_bytes()
    assert repeated['counts'] == clean['counts']


def test_immutable_manifest_and_reserved_guard(tmp_path, candles):
    run_search(config(budget=1), base=tmp_path, candles=candles, progress=False)
    with pytest.raises(ValueError, match='Frozen'):
        run_search(config(budget=2), base=tmp_path, candles=candles, resume=True, progress=False)
    with pytest.raises(ValueError, match='reserved'):
        config(reserved_start=T)


def test_journal_duplicate_rejected(tmp_path):
    p = tmp_path/'journal.jsonl'
    p.write_text('{"hash":"a","stage":1}\n'*2)
    with pytest.raises(ValueError, match='Duplicate'):
        read_journal(p)
