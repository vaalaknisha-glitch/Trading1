"""Phase-gated, append-only OOS validation and diagnostic neighbor evaluation."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from backend.market.models import utc_datetime
from ..models import StrategyDefinition
from ..search import digest, code_hash, append, read_journal, write_json, experiment_lock
from ..search_cache import ExperimentEvaluator
from ..search_space import SCENARIOS, strategy_hash
from ..evaluator import metrics, trade_costs
from .protocol import (SEARCH_FINGERPRINT, RANGES, PROTOCOL, validation_flags, survivor,
                       make_neighbors, robustness, stability, combined)
from .data import load_period

SOURCE = Path('data/strategy_lab/search/ada_train_9b_v1')
ROOT = Path('data/strategy_lab/validation/ada_9c_v1')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source():
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    assert manifest['fingerprint'] == SEARCH_FINGERPRINT
    assert digest({k: v for k, v in manifest.items() if k != 'fingerprint'}) == SEARCH_FINGERPRINT
    assert manifest['code_sha256'] == code_hash(), '9B evaluator/search code changed'
    assert manifest['scenarios'] == {k: v.model_dump(mode='json') for k, v in SCENARIOS.items()}
    shortlist = json.loads((SOURCE/'shortlist.json').read_text())
    assert len(shortlist) == 50 and len({r['hash'] for r in shortlist}) == 50
    for row in shortlist:
        assert strategy_hash(StrategyDefinition.model_validate(row['strategy'])) == row['hash']
    return shortlist, dict(search_fingerprint=SEARCH_FINGERPRINT,
        shortlist_sha256=file_hash(SOURCE/'shortlist.json'), search_manifest_sha256=file_hash(SOURCE/'manifest.json'),
        evaluator_sha256=file_hash(Path(__file__).parents[1]/'evaluator.py'),
        lab_code_sha256=code_hash(), train_data_sha256=manifest['data_sha256'])


def freeze(path, value):
    canonical = json.loads(json.dumps(value))
    if path.exists():
        if json.loads(path.read_text()) != canonical:
            raise ValueError('Frozen artifact mismatch: '+str(path))
    else:
        write_json(path, canonical)


def assert_final_gate(root):
    path = root/'pre_final_freeze.json'
    if not path.exists():
        raise ValueError('FINAL TEST forbidden before survivor/neighbor freeze')
    proof = json.loads(path.read_text())
    for name, fingerprint in proof['files'].items():
        if file_hash(root/name) != fingerprint:
            raise ValueError('Frozen pre-final artifact changed: '+name)
    return proof


def evaluate(engine, strategy, period, *, keep_trades=False):
    start, end = RANGES[period]
    raw = engine.evaluate(strategy, start, end, _fingerprint=False)
    out = dict(scenarios={}, signals=len(raw['signals']), open_positions=int(raw['open_position'] is not None),
               pending_signals=int(raw['pending_signal'] is not None))
    for name, costs in SCENARIOS.items():
        out['scenarios'][name] = metrics([t | trade_costs(t['entry'], t['exit_price'], t['risk'], strategy.direction, costs)
                                        for t in raw['closed_trades']])
    record = dict(result=out)
    if keep_trades:
        record['trades'] = raw['closed_trades']
    return record


class Pause(Exception):
    pass


def run(*, resume=False, root=ROOT, stop_after=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    began = perf_counter()
    evaluated, reused = 0, 0
    with experiment_lock(root):
        shortlist, source_meta = load_source()
        original = {r['hash']: r for r in shortlist}
        # Coverage/fingerprinting is not candidate-performance evaluation.
        datasets, ranges = {}, {}
        for period in RANGES:
            datasets[period], ranges[period] = load_period(period)
        assert ranges['TRAIN']['data_sha256'] == source_meta['train_data_sha256'], 'TRAIN inputs differ from frozen 9B'
        protocol_code = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        manifest = dict(protocol=PROTOCOL, source=source_meta, data=ranges, validation_code=protocol_code,
            cost_profiles={k: v.model_dump(mode='json') for k, v in SCENARIOS.items()},
            candidates=[dict(hash=r['hash'], strategy=r['strategy']) for r in shortlist])
        manifest['fingerprint'] = digest(manifest)
        if (root/'manifest.json').exists() and not resume:
            raise ValueError('Existing validation; use --resume')
        if resume and not (root/'manifest.json').exists():
            raise ValueError('No validation manifest to resume')
        freeze(root/'manifest.json', manifest)
        engines = {}
        def engine(period):
            if period == 'FINAL_TEST':
                assert_final_gate(root)
            if period not in engines:
                engines[period] = ExperimentEvaluator(datasets[period])
            return engines[period]
        journals = {}
        for name in ('validation_results', 'original_train_trades', 'neighbor_results', 'final_test_results'):
            journals[name] = {(r['hash'], r['stage']): r for r in read_journal(root/(name+'.jsonl'))}
        def persist(name, identity, period, payload, actually_evaluated=True):
            nonlocal evaluated, reused
            record = dict(hash=identity, stage=period, **payload)
            append(root/(name+'.jsonl'), record)
            journals[name][identity, period] = record
            if actually_evaluated:
                evaluated += 1
            else:
                reused += 1
            if evaluated and evaluated % 10 == 0:
                print(json.dumps(dict(phase=name, new_evaluations=evaluated, reused=reused)), flush=True)
            if stop_after is not None and evaluated >= stop_after:
                raise Pause()
            return record
        try:
            # 1. Every original candidate is validated before any selection.
            for row in shortlist:
                h = row['hash']
                if (h, 'VALIDATION') not in journals['validation_results']:
                    payload = evaluate(engine('VALIDATION'), StrategyDefinition.model_validate(row['strategy']), 'VALIDATION', keep_trades=True)
                    payload['flags'] = validation_flags(payload['result'])
                    persist('validation_results', h, 'VALIDATION', payload)
            validation = {h: r for (h, _), r in journals['validation_results'].items()}
            assert set(validation) == set(original)
            # 2. Eligibility depends only on unchanged TRAIN + VALIDATION.
            survivors = [r for r in shortlist if survivor(r['result'], validation[r['hash']]['result'])]
            plan = {r['hash']: make_neighbors(StrategyDefinition.model_validate(r['strategy'])) for r in survivors}
            freeze(root/'survivors.json', dict(hashes=[r['hash'] for r in survivors],
                strategies=[r['strategy'] for r in survivors], neighbors=plan,
                selection=PROTOCOL['survivor_rules'], validation_sha256=file_hash(root/'validation_results.jsonl')))
            # Reconstruct original TRAIN trades only for chronological accounting.
            # Equality with saved 9B metrics is required before proceeding.
            for row in survivors:
                h = row['hash']
                if (h, 'TRAIN') not in journals['original_train_trades']:
                    payload = evaluate(engine('TRAIN'), StrategyDefinition.model_validate(row['strategy']), 'TRAIN', keep_trades=True)
                    assert payload['result'] == row['result'], 'Reconstructed TRAIN differs from 9B'
                    persist('original_train_trades', h, 'TRAIN', payload)
            # 3. Immediate one-factor neighbors; no changes to any original.
            for variants in plan.values():
                for variant in variants:
                    h = variant['hash']
                    for period in ('TRAIN', 'VALIDATION'):
                        if (h, period) in journals['neighbor_results']:
                            continue
                        if h in original:
                            result = original[h]['result'] if period == 'TRAIN' else validation[h]['result']
                            persist('neighbor_results', h, period, dict(result=result, reused_from='frozen_original'), False)
                        else:
                            payload = evaluate(engine(period), StrategyDefinition.model_validate(variant['strategy']), period)
                            persist('neighbor_results', h, period, payload)
            robust = {}
            for h, variants in plan.items():
                pairs = [{p: journals['neighbor_results'][v['hash'], p]['result'] for p in ('TRAIN', 'VALIDATION')} for v in variants]
                robust[h] = robustness(pairs)
            freeze(root/'robustness.json', robust)
            # Empty journals are explicit too, enabling an honest zero-survivor run.
            for name in ('neighbor_results.jsonl', 'original_train_trades.jsonl'):
                (root/name).touch(exist_ok=True)
            # 4. Commit survivor/neighbor state before touching FINAL performance.
            freeze(root/'pre_final_freeze.json', dict(original_hashes=[r['hash'] for r in survivors],
                files={name: file_hash(root/name) for name in ('survivors.json', 'robustness.json',
                    'neighbor_results.jsonl', 'original_train_trades.jsonl', 'validation_results.jsonl')}))
            # 5. Original survivors only, including FRAGILE: no post-hoc gate.
            proof = assert_final_gate(root)
            for row in survivors:
                h = row['hash']
                assert h in proof['original_hashes'] and row['strategy'] == original[h]['strategy']
                if (h, 'FINAL_TEST') not in journals['final_test_results']:
                    payload = evaluate(engine('FINAL_TEST'), StrategyDefinition.model_validate(row['strategy']), 'FINAL_TEST', keep_trades=True)
                    persist('final_test_results', h, 'FINAL_TEST', payload)
            (root/'final_test_results.jsonl').touch(exist_ok=True)
            final = {h: r for (h, _), r in journals['final_test_results'].items()}
            assert set(final) == set(proof['original_hashes'])
            summary = []
            for row in survivors:
                h = row['hash']
                periods = dict(TRAIN=row['result'], VALIDATION=validation[h]['result'], FINAL_TEST=final[h]['result'])
                all_trades = journals['original_train_trades'][h, 'TRAIN']['trades']+validation[h]['trades']+final[h]['trades']
                frequency = {p: r['scenarios']['A_GROSS']['trades']/((utc_datetime(RANGES[p][1])-utc_datetime(RANGES[p][0])).total_seconds()/86400)
                             for p, r in periods.items()}
                summary.append(dict(hash=h, strategy=row['strategy'], periods=periods, trades_per_day=frequency,
                    robustness=robust[h], flags=stability(periods, robust[h]['label']), combined=combined(all_trades)))
            write_json(root/'three_period_summary.json', summary)
            flags = {label: sum(r['flags'][label] for r in validation.values()) for label in
                     ('LOW_OOS_SAMPLE', 'VALIDATION_GROSS_SURVIVES', 'VALIDATION_MAKER_SURVIVES', 'VALIDATION_TAKER_SURVIVES')}
            totals = dict(validation_evaluated=len(validation), validation_flags=flags, survivors=len(survivors),
                neighbor_links=sum(len(v) for v in plan.values()), unique_neighbors=len({v['hash'] for variants in plan.values() for v in variants}),
                neighbor_period_records=len(journals['neighbor_results']),
                robustness_counts=dict(Counter(r['label'] for r in robust.values())), final_evaluated=len(final),
                three_period_maker_positive=sum(r['flags']['3_PERIOD_MAKER_POSITIVE'] for r in summary),
                three_period_taker_positive=sum(r['flags']['3_PERIOD_TAKER_POSITIVE'] for r in summary),
                robust_three_period_maker_sufficient_final=sum(r['flags']['3_PERIOD_MAKER_POSITIVE'] and r['flags']['ROBUST_NEIGHBORS'] and not r['flags']['LOW_FINAL_SAMPLE'] for r in summary),
                status='COMPLETE_VALIDATION_ONLY', fingerprint=manifest['fingerprint'])
            write_json(root/'summary.json', totals)
            from .report import write_report
            write_report(root, shortlist, validation, summary, totals)
            result = totals
        except Pause:
            result = dict(status='PAUSED', fingerprint=manifest['fingerprint'])
        elapsed = perf_counter()-began
        timings = root/'timing.json'
        history = json.loads(timings.read_text()) if timings.exists() else {'sessions': []}
        history['sessions'].append(dict(seconds=elapsed, new_evaluations=evaluated, reused=reused, status=result['status']))
        history['total_seconds'] = sum(s['seconds'] for s in history['sessions'])
        write_json(timings, history)
        return result | dict(seconds=elapsed, new_evaluations=evaluated, reused=reused)
