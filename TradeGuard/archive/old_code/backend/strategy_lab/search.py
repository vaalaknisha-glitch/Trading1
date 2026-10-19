"""Immutable train-only search manifest and append-only resumable stage journal."""
import hashlib
import json
import os
import platform
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from time import perf_counter
import polars as pl
from backend.market.models import Candle
from .models import MINUTES
from .search_cache import ExperimentEvaluator
from .search_space import SearchConfig, SPACE, SCENARIOS, generate, neighbors
from .search_report import stage1_reasons, classify, pareto, diverse, counts
from .formatting import pretty


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_train(config):
    candles, coverage = {}, {}
    data_hash = hashlib.sha256()
    for tf, minutes in MINUTES.items():
        path = config.cache/f'symbol={config.symbol}'/f'interval={minutes}.parquet'
        # Predicate selection before materialization: never feed reserved candles.
        frame = pl.scan_parquet(path).filter(
            pl.col('timestamp')+pl.duration(minutes=minutes) <= config.train_end
        ).sort('timestamp').collect()
        rows = [Candle.model_validate(r) for r in frame.to_dicts()]
        if not rows or rows[0].timestamp > config.train_start or rows[-1].timestamp+timedelta(minutes=2*minutes) <= config.train_end:
            raise ValueError('Missing TRAIN coverage: '+tf)
        if any(not c.confirmed for c in rows):
            raise ValueError('Unconfirmed TRAIN candle')
        for c in rows:
            data_hash.update(c.model_dump_json().encode())
        candles[tf] = rows
        coverage[tf] = dict(rows=len(rows), first_open=rows[0].timestamp.isoformat(),
            last_close=(rows[-1].timestamp+timedelta(minutes=minutes)).isoformat(),
            gaps=0)  # SeriesCache validates continuity before manifest creation.
    return candles, coverage, data_hash.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


@contextmanager
def experiment_lock(root):
    with (root/'.lock').open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def read_journal(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    # Only an incomplete final append can be discarded, never a committed row.
    boundary = data.rfind(b'\n')+1
    if boundary != len(data):
        with path.open('r+b') as f:
            f.truncate(boundary)
        data = data[:boundary]
    rows = [json.loads(line) for line in data.splitlines()]
    keys = [(r['hash'], r['stage']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate committed stage in journal')
    return rows


def append(path, row):
    with path.open('ab') as f:
        f.write((json.dumps(row, sort_keys=True, allow_nan=False)+'\n').encode())
        f.flush(); os.fsync(f.fileno())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def run_search(config, *, resume=False, stop_after=None, base=Path('data/strategy_lab/search'),
               candles=None, progress=True):
    start_clock = perf_counter()
    root = Path(base)/config.experiment_id
    root.mkdir(parents=True, exist_ok=True)
    with experiment_lock(root):
        candidates, generation = generate(config.budget, config.seed)
        if candles is None:
            candles, coverage, data_hash = load_train(config)
        else:  # Test injection; no external state needed.
            coverage = {tf: {'rows': len(rows)} for tf, rows in candles.items()}
            data_hash = digest({tf: [c.model_dump(mode='json') for c in rows] for tf, rows in candles.items()})
        engine = ExperimentEvaluator(candles)
        manifest = dict(schema_version=1, config=config.model_dump(mode='json'), space=SPACE,
            scenarios={k: v.model_dump(mode='json') for k, v in SCENARIOS.items()},
            generation=generation, candidate_hashes=[s.id for s in candidates],
            data_sha256=data_hash, code_sha256=code_hash(), coverage=coverage,
            python=platform.python_version(), numpy=__import__('numpy').__version__,
            frontier_scenario='C_MAKER_STRESS', frontier_grouping='direction',
            status='TRAIN_ONLY_NOT_APPROVED', reserved_periods_excluded=True)
        manifest = json.loads(json.dumps(manifest))
        manifest['fingerprint'] = digest(manifest)
        manifest_path = root/'manifest.json'
        if manifest_path.exists():
            if not resume:
                raise ValueError('Experiment exists: use --resume')
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('Frozen config, code or data changed; resume refused')
        else:
            if resume:
                raise ValueError('No existing experiment to resume')
            with manifest_path.open('x', encoding='utf-8') as f:
                json.dump(manifest, f, indent=2)
        journal = root/'candidate_results.jsonl'
        rows = read_journal(journal)
        indexed = {(r['hash'], r['stage']): r for r in rows}
        allowed = set(manifest['candidate_hashes'])
        if any(r['hash'] not in allowed or r['stage'] not in (1, 2) for r in rows):
            raise ValueError('Foreign journal record')
        early_end = min(config.train_end, config.train_start+timedelta(days=config.stage1_days))
        evaluations = 0
        loop_clock = perf_counter()
        for index, strategy in enumerate(candidates):
            if stop_after is not None and index >= stop_after:
                break
            base_row = dict(hash=strategy.id, strategy=strategy.model_dump(mode='json'), neighbors=neighbors(strategy))
            first = indexed.get((strategy.id, 1))
            if first is None:
                before = perf_counter()
                try:
                    result = engine.scenarios(strategy, config.train_start, early_end)
                    reasons = stage1_reasons(result, config)
                    first = base_row | dict(stage=1, result=result, rejected=reasons)
                except ValueError as exc:
                    first = base_row | dict(stage=1, result=None, rejected=['INVALID'], error=str(exc))
                append(journal, first)
                append(root/'stage_timing.jsonl', dict(hash=strategy.id, stage=1, seconds=perf_counter()-before))
                indexed[strategy.id, 1] = first; rows.append(first); evaluations += 1
            if not first['rejected'] and (strategy.id, 2) not in indexed:
                before = perf_counter()
                result = engine.scenarios(strategy, config.train_start, config.train_end)
                second = base_row | dict(stage=2, result=result, classification=classify(result, config))
                append(journal, second)
                append(root/'stage_timing.jsonl', dict(hash=strategy.id, stage=2, seconds=perf_counter()-before))
                indexed[strategy.id, 2] = second; rows.append(second); evaluations += 1
            if progress and (index+1) % 25 == 0:
                elapsed = perf_counter()-loop_clock
                remaining = max(0, min(stop_after or config.budget, config.budget)-index-1)
                print(json.dumps(dict(generated=config.budget, evaluated=index+1,
                    survivors=sum(r['stage'] == 2 for r in rows),
                    eta_seconds=round(elapsed/max(1, evaluations)*remaining*2))), flush=True)
        full = [r for r in rows if r['stage'] == 2]
        frontier = pareto(full)
        shortlist = diverse(frontier, config.shortlist_limit)
        totals = generation | counts(full) | dict(stage1_evaluated=sum(r['stage'] == 1 for r in rows),
            stage1_rejected=sum(r['stage'] == 1 and bool(r['rejected']) for r in rows),
            frontier=len(frontier), shortlist=len(shortlist))
        totals['complete'] = totals['stage1_evaluated'] == config.budget and totals['stage2_evaluated']+totals['stage1_rejected'] == config.budget
        write_json(root/'frontier.json', frontier)
        write_json(root/'shortlist.json', shortlist)
        write_json(root/'summary.json', totals)
        timing = dict(session_seconds=perf_counter()-start_clock, evaluation_seconds=perf_counter()-loop_clock,
            new_stage_evaluations=evaluations, cache_hits=engine.cache_hits, cache_misses=engine.cache_misses,
            unique_indicator_series=len(engine.data.cache), family_passes=len(engine.data.families))
        append(root/'sessions.jsonl', timing)
        sessions = read_journal_unkeyed(root/'sessions.jsonl')
        write_json(root/'timing.json', dict(sessions=sessions, total_session_seconds=sum(s['session_seconds'] for s in sessions)))
        lines = ['# 9B — TRAIN ONLY; no candidate approved', '',
            f'Train: {config.train_start.isoformat()} → {config.train_end.isoformat()}',
            f'Frozen manifest: {manifest["fingerprint"]}', '', '```json', json.dumps(totals, indent=2), '```',
            'Cost survival counts overlap: maker/taker stress expectancy > 0, including LOW_SAMPLE.',
            'Frontier: maker-stress expectancy/PF/trade count maximized, drawdown minimized; separate directions.',
            'Shortlist is diverse descriptive TRAIN selection, not validation or production approval.',
            'Costs are per-side research scenarios. No queue/funding/spread/market impact; no OOS or neighbor tests.', '']
        for row in shortlist:
            from .models import StrategyDefinition
            lines.extend(['```text', pretty(StrategyDefinition.model_validate(row['strategy'])), '```',
                          '```json', json.dumps(row['result']['scenarios'], indent=2), '```'])
        (root/'search_report.md').write_text('\n'.join(lines), encoding='utf-8')
        return dict(root=str(root), counts=totals, timing=timing, fingerprint=manifest['fingerprint'])


def read_journal_unkeyed(path):
    data = path.read_bytes()
    boundary = data.rfind(b'\n')+1
    if boundary != len(data):
        with path.open('r+b') as f:
            f.truncate(boundary)
    return [json.loads(line) for line in data[:boundary].splitlines() if line]
