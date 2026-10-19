"""One descriptive pass over cached market data and existing A/B trades."""
import json
from pathlib import Path
from time import perf_counter
import polars as pl
from ..models import StrategyDefinition
from ..search import write_json, digest
from ..validation.run import file_hash, freeze, load_source, assert_final_gate
from ..validation.data import load_period
from ..validation.protocol import RANGES
from .features import PROTOCOL, market_features
from .analysis import market_summary, annotate, performance, group_performance, cost_geometry, regime_drift

ROOT = Path('data/strategy_lab/diagnostics/9d_a')
SOURCE = Path('data/strategy_lab/validation/ada_9c_v1')


def run():
    started = perf_counter()
    _, search_meta = load_source()
    assert_final_gate(SOURCE)
    survivors = json.loads((SOURCE/'survivors.json').read_text())
    definitions = {s['id']: StrategyDefinition.model_validate(s) for s in survivors['strategies']}
    names = {h: chr(65+i) for i, h in enumerate(definitions)}
    source_files = {'TRAIN': 'original_train_trades.jsonl', 'VALIDATION': 'validation_results.jsonl',
                    'FINAL_TEST': 'final_test_results.jsonl'}
    records = {p: {r['hash']: r for r in map(json.loads, (SOURCE/name).read_text().splitlines()) if r['hash'] in definitions}
               for p, name in source_files.items()}
    datasets, coverage = {}, {}
    for p in RANGES:
        datasets[p], coverage[p] = load_period(p)
    manifest = dict(protocol=PROTOCOL, source=search_meta, ranges=coverage, candidates=names,
        source_sha256={name: file_hash(SOURCE/name) for name in source_files.values()},
        code_sha256={p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        scope='Existing A/B closed trades only; no strategy evaluation, search, filters or mutation')
    manifest['fingerprint'] = digest(manifest)
    ROOT.mkdir(parents=True, exist_ok=True)
    freeze(ROOT/'manifest.json', manifest)  # Before reading any regime-performance result.
    markets, annotations, observations, totals = {}, [], [], {}
    for p, (start, end) in RANGES.items():
        features = market_features(datasets[p], start, end)
        markets[p] = market_summary(features)
        observations.extend(dict(period=p, **f) for f in features)
        totals[p] = {}
        for h, strategy in definitions.items():
            annotated = annotate(records[p][h]['trades'], strategy, p, features, datasets[p]['5m'])
            expected = records[p][h]['result']['scenarios']
            totals[p][h] = performance(annotated)
            for a, b in [('gross_expectancy_R', 'A_GROSS'), ('maker_expectancy_R', 'C_MAKER_STRESS'), ('taker_expectancy_R', 'E_TAKER_STRESS')]:
                actual = totals[p][h][a]
                prior = expected[b]['net_expectancy_R']
                assert actual is not None and abs(actual-prior) < 1e-12, 'Annotation changed trade performance'
            annotations.extend(annotated)
    write_json(ROOT/'market_periods.json', markets)
    pl.DataFrame(observations).write_parquet(ROOT/'market_observations.parquet', compression='zstd')
    pl.DataFrame(annotations).write_parquet(ROOT/'trade_annotations.parquet', compression='zstd')
    grouped = group_performance(annotations)
    write_json(ROOT/'regime_performance.json', dict(overall=totals, buckets=grouped))
    write_json(ROOT/'cost_geometry.json', cost_geometry(annotations))
    original_results = {h: {p: records[p][h]['result'] for p in RANGES} for h in definitions}
    drift = regime_drift(markets, annotations, original_results)
    write_json(ROOT/'regime_drift.json', drift)
    from .report import write_report
    write_report(ROOT, names, markets, totals, grouped, drift)
    for name, prior in manifest['source_sha256'].items():
        assert file_hash(SOURCE/name) == prior
    elapsed = perf_counter()-started
    result = dict(status='COMPLETE_DIAGNOSTICS_ONLY', seconds=elapsed, observations=len(observations),
                  trades=len(annotations), source_outcomes_unchanged=True, new_strategy_evaluations=0,
                  fingerprint=manifest['fingerprint'])
    write_json(ROOT/'timing.json', result)
    return result
