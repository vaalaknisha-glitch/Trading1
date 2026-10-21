"""Resumable offline policy-improvement experiment. No production writes/deploy.

Labels: force action now, then re-decide with frozen incumbent every closed 5m.
Audit: execute the candidate itself recursively, against incumbent on same entries
and against the rule exit without AI (always KEEP: 2 ATR stop, 2R target, trail after +1R, 6 h).
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import joblib
import numpy as np

from . import aligned_entry
from .aligned_entry import atomic_json, sha, teacher_cutoff
from .config import HOME, Settings
from .dynamic_exit import ACTIONS
from .sequential_exit import (MarketPath, BatchedPolicy, IncompletePath,
                              UnsupportedDecision, episode, episode_labels)
from .store import dump

ROOT = HOME / 'sequential_exit_v2'
VERSION = 'FORCE_ACTION_THEN_REDECIDE_5M_V2'
PROJECT = Path(__file__).resolve().parents[2]
# Near-zero ATR (a coin standing still) turned single episodes into -77 896 R and the audit means into -700 R.
# Audit statistics cap each episode; the decision compares clipped means.
CLIP_R = 10.0


class RulePolicy:
    """Exit without AI: never acts, so only the stop, target, default trail and time limit close the trade."""
    def decide_many(self, features, positions, price, now, atr):
        return [dict(action='KEEP') for _ in positions]


def dependencies():
    files = [Path(__file__), Path(aligned_entry.__file__)]
    for name in ('sequential_exit', 'exit_learning', 'action_learning', 'experience', 'dynamic_exit', 'config', 'store'):
        files.append(Path(__file__).with_name(name + '.py'))
    for name in ('backend/ada_bot/evolution/features.py', 'backend/ada_bot/volume_learning.py',
                 'backend/strategy_lab/opportunity/features.py', 'backend/market/models.py'):
        files.append(PROJECT / name)
    for folder in ('backend/indicators', 'backend/structure'):
        files.extend((PROJECT / folder).glob('*.py'))
    return {p.relative_to(PROJECT).as_posix(): sha(p) for p in sorted(set(files))}


def snapshot(source, target):
    if not target.exists():
        for _ in range(3):
            before = source.stat()
            content = source.read_bytes()
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                tmp = target.with_suffix('.tmp')
                tmp.write_bytes(content)
                tmp.replace(target)
                return
            time.sleep(.05)
        raise ValueError('Source changed while freezing: ' + source.name)


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifest.json'
    if manifest.exists():
        return json.loads(manifest.read_text(encoding='utf8'))
    teacher = root / 'teacher.joblib'
    snapshot(HOME / 'dynamic_exit/policy.joblib', teacher)
    bundle = joblib.load(teacher)
    settings = root / 'settings.json'
    if not settings.exists():
        with sqlite3.connect(f'file:{(HOME / "state.sqlite").as_posix()}?mode=ro', uri=True) as db:
            row = db.execute("SELECT v FROM kv WHERE k='settings'").fetchone()
        atomic_json(settings, Settings(**(json.loads(row[0]) if row else {})).model_dump())
    c = Settings(**json.loads(settings.read_text(encoding='utf8')))
    if any(c.model_dump()[k] != v for k, v in bundle['meta']['contract'].items()):
        raise ValueError('Frozen exit execution contract differs from current settings')
    inventory = root / 'source_inventory.json'
    if not inventory.exists():
        previous = json.loads((HOME / 'aligned_entry_v1/manifest.json').read_text(encoding='utf8'))
        atomic_json(inventory, dict(files=sorted(p.name for p in (HOME / 'candles').glob('*.npy')),
                                   previous_experiment_end=max(s['end'] for s in previous['sources'])))
    inventory_data = json.loads(inventory.read_text(encoding='utf8'))
    folder = root / 'sources'
    folder.mkdir(exist_ok=True)
    sources = []
    for name in inventory_data['files']:
        path = folder / name
        snapshot(HOME / 'candles' / name, path)
        data = np.load(path)
        sources.append(dict(file=name, sha256=sha(path), start=float(data[0, 0]), end=float(data[-1, 0] + 60)))
    cutoff = teacher_cutoff(bundle)
    meta = dict(version=VERSION, created=time.time(), teacher_sha256=sha(teacher), teacher_cutoff=cutoff,
                dependencies=dependencies(), settings=c.model_dump(), names=bundle['names'], sources=sources,
                sampling_seconds=7200, decision_seconds=300,
                audit_cut=max(inventory_data['previous_experiment_end'], cutoff + 3 * 86400),
                previous_experiment_end=inventory_data['previous_experiment_end'],
                target='Q(frozen teacher after forced action) minus close-now net R',
                training='One policy improvement; fixed existing HGB configs; inner chronological 70/30',
                validation='Candidate self-rollout vs teacher, identical entries after previous experiment data end',
                fidelity='1m OHLC; unknown spread, modeled fees/slippage, stop-first, minute-close trailing',
                limitations=['One iteration is not a converged optimal policy',
                             'Overlapping counterfactuals, not a funded portfolio',
                             'Small fresh audit; no automatic deployment',
                             'Missing decisions/paths excluded, not zero-filled'])
    atomic_json(manifest, meta)
    return meta


def verify(root, meta):
    if meta['version'] != VERSION or dependencies() != meta['dependencies']:
        raise ValueError('Frozen protocol/code changed')
    if sha(root / 'teacher.joblib') != meta['teacher_sha256']:
        raise ValueError('Frozen teacher changed')
    if json.loads((root / 'settings.json').read_text(encoding='utf8')) != meta['settings']:
        raise ValueError('Frozen settings changed')
    for source in meta['sources']:
        if sha(root / 'sources' / source['file']) != source['sha256']:
            raise ValueError('Frozen source changed: ' + source['file'])


def load_market(root, source, meta):
    path = root / 'features' / Path(source['file']).with_suffix('.npz')
    stamp = path.with_suffix('.sha256')
    if path.exists() and stamp.exists() and sha(path) != stamp.read_text(encoding='ascii'):
        raise ValueError('Feature cache changed')
    minutes, times, x = aligned_entry.feature_cache(root, source, meta)
    if not stamp.exists():
        stamp.write_text(sha(path), encoding='ascii')
    return MarketPath(minutes, times, x, meta['names'])


def planned(market, c, meta, stage):
    times = market.times
    end = times + c.max_hold_hours * 3600
    valid = ((times % meta['sampling_seconds'] == 0) & (times > meta['teacher_cutoff']) &
             (times >= market.minutes[0, 0] + 3 * 86400) & (end <= market.minutes[-1, 0] + 60))
    # Every state and counterfactual branch of an episode remains on one side.
    valid &= end < meta['audit_cut'] if stage == 'TRAIN' else times >= meta['audit_cut']
    return np.flatnonzero(valid).tolist()


def candidate(root, db, meta, protocol):
    import backend.multi_market.action_learning as learning
    learning.TRAIN_THREADS = 2
    frozen = root / 'candidate.json'
    path = root / 'candidate.joblib'
    if frozen.exists():
        info = json.loads(frozen.read_text(encoding='utf8'))
        if info['protocol_sha256'] != protocol or sha(path) != info['sha256']:
            raise ValueError('Candidate checkpoint changed')
        return joblib.load(path), info
    data = []
    for raw, in db.execute("SELECT body FROM jobs WHERE stage='TRAIN' AND status='COMPLETE' ORDER BY opened,symbol,side"):
        data.extend(json.loads(raw)['states'])
    if len(data) < 400:
        raise ValueError('Insufficient complete sequential exit states')
    x = np.asarray([r['x'] for r in data], dtype=float)
    y = np.asarray([r['y'] for r in data], dtype=float)
    opened = np.asarray([r['opened'] for r in data])
    ends = np.asarray([r['end'] for r in data])
    unique = np.unique(opened)
    cut = float(unique[int(len(unique) * .7)])
    models, metrics = {}, {}
    for j, a in enumerate(ACTIONS[:-1]):
        models[a], metrics[a] = learning.fit_head(x, y[:, j], opened, ends, cut)
    info = dict(created=time.time(), target=meta['target'], active=False, deployed=False,
                teacher_sha256=meta['teacher_sha256'], protocol_sha256=protocol,
                rows=len(data), train_entry_groups=len(unique), internal_cut=cut,
                observed_until=float(ends.max()), metrics=metrics,
                contract={k:meta['settings'][k] for k in ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')})
    bundle = dict(models=models, names=meta['names'], meta=info)
    tmp = path.with_suffix('.tmp')
    joblib.dump(bundle, tmp)
    tmp.replace(path)
    info = {**info, 'sha256':sha(path)}
    atomic_json(frozen, info)  # Candidate frozen before any outer audit call.
    return bundle, info


def summarize(db, meta, info):
    pairs = [(t, side, json.loads(raw)) for t, side, raw in db.execute(
        "SELECT opened,side,body FROM jobs WHERE stage='AUDIT' AND status='COMPLETE' ORDER BY opened,symbol,side")]

    def statistics(rows):
        if not rows:
            return dict(pairs=0, time_groups=0, teacher_mean_r=None, candidate_mean_r=None, difference_r=None)
        old = np.clip([r[2]['teacher']['reward'] for r in rows], -CLIP_R, CLIP_R)
        new = np.clip([r[2]['candidate']['reward'] for r in rows], -CLIP_R, CLIP_R)
        groups = np.asarray([r[0] for r in rows])

        def clustered(diff):
            # Pairs of one entry time share the market path: the error is counted over time groups, not pairs.
            means = np.asarray([diff[groups == g].mean() for g in np.unique(groups)])
            return float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None

        result = dict(pairs=len(rows), time_groups=len({r[0] for r in rows}), utc_days=len({int(r[0] // 86400) for r in rows}),
                      first_entry=min(r[0] for r in rows), last_entry=max(r[0] for r in rows), clip_r=CLIP_R,
                      teacher_mean_r=float(old.mean()), candidate_mean_r=float(new.mean()),
                      difference_r=float((new-old).mean()), difference_se=clustered(new-old),
                      candidate_win_rate=float((new>0).mean()), teacher_win_rate=float((old>0).mean()))
        if all('rule' in r[2] for r in rows):
            rule = np.clip([r[2]['rule']['reward'] for r in rows], -CLIP_R, CLIP_R)
            result.update(rule_mean_r=float(rule.mean()), rule_win_rate=float((rule>0).mean()),
                          candidate_minus_rule_r=float((new-rule).mean()), candidate_minus_rule_se=clustered(new-rule),
                          teacher_minus_rule_r=float((old-rule).mean()), teacher_minus_rule_se=clustered(old-rule))
        return result

    counts = [dict(stage=stage, status=status, count=count) for stage, status, count in db.execute(
        'SELECT stage,status,count(*) FROM jobs GROUP BY stage,status')]
    return dict(state='EVALUATED_NOT_DEPLOYED' if pairs else 'INSUFFICIENT_AUDIT_DATA', created=time.time(), deployed=False,
                protocol_sha256=info['protocol_sha256'], candidate_sha256=info['sha256'],
                candidate=info, audit=statistics(pairs), counts=counts,
                by_side={s:statistics([r for r in pairs if r[1]==s]) for s in ('LONG','SHORT')},
                by_utc_day={day:statistics([r for r in pairs if int(r[0]//86400)==day])
                            for day in sorted({int(r[0]//86400) for r in pairs})},
                limitations=meta['limitations'], fidelity=meta['fidelity'])


def run(root=ROOT, max_jobs=None):
    started = time.time()
    meta = freeze(root)
    verify(root, meta)
    protocol = hashlib.sha256(dump(meta).encode()).hexdigest()
    db = sqlite3.connect(root / 'checkpoint.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS identity(hash TEXT PRIMARY KEY)')
    db.execute('''CREATE TABLE IF NOT EXISTS jobs(stage TEXT,symbol TEXT,opened REAL,side TEXT,
               status TEXT,body TEXT,PRIMARY KEY(stage,symbol,opened,side))''')
    old = db.execute('SELECT hash FROM identity').fetchone()
    if old and old[0] != protocol:
        db.close()
        raise ValueError('Checkpoint protocol mismatch')
    db.execute('INSERT OR IGNORE INTO identity VALUES (?)', (protocol,))
    db.commit()
    before = db.execute('SELECT count(*) FROM jobs').fetchone()[0]
    new = 0

    def progress(state, **extra):
        atomic_json(root / 'progress.json', dict(state=state, updated=time.time(), protocol_sha256=protocol,
                    completed_jobs=before+new, resumed_from=before, new_jobs=new,
                    runtime_seconds=time.time()-started, deployed=False, **extra))

    try:
        if (root / 'summary.json').exists():
            return json.loads((root / 'summary.json').read_text(encoding='utf8'))
        teacher = BatchedPolicy(joblib.load(root / 'teacher.joblib'))
        c = Settings(**meta['settings'])
        for stage in ('TRAIN', 'AUDIT'):
            if stage == 'AUDIT':
                progress('TRAINING')
                bundle, info = candidate(root, db, meta, protocol)
                challenger = BatchedPolicy(bundle)
            for source in meta['sources']:
                symbol = Path(source['file']).stem
                progress('PREPARING_SOURCE', stage=stage, symbol=symbol)
                market = load_market(root, source, meta)
                for i in planned(market, c, meta, stage):
                    for side in ('LONG', 'SHORT'):
                        key = (stage, symbol, float(market.times[i]), side)
                        if db.execute('SELECT 1 FROM jobs WHERE stage=? AND symbol=? AND opened=? AND side=?', key).fetchone():
                            continue
                        if max_jobs is not None and new >= max_jobs:
                            progress('PAUSED_CHECKPOINT', stage=stage)
                            return
                        try:
                            if stage == 'TRAIN':
                                body = episode_labels(market, i, side, c, teacher, symbol=symbol)
                            else:
                                body = dict(teacher=episode(market, i, side, c, teacher, symbol=symbol),
                                            candidate=episode(market, i, side, c, challenger, symbol=symbol),
                                            rule=episode(market, i, side, c, RulePolicy(), symbol=symbol))
                            status = 'COMPLETE'
                        except (IncompletePath, UnsupportedDecision) as exc:
                            status, body = 'UNAVAILABLE', dict(reason=str(exc))
                        with db:
                            db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?)', (*key, status, dump(body)))
                        new += 1
                        if new % 5 == 0:
                            progress('LABELING' if stage == 'TRAIN' else 'EVALUATING', stage=stage, symbol=symbol)
        result = summarize(db, meta, info)
        result['current_run_seconds'] = time.time()-started
        result['wall_seconds_since_freeze'] = time.time()-meta['created']
        atomic_json(root / 'summary.json', result)
        progress(result['state'])
        return result
    except Exception as exc:
        progress('ERROR', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        db.close()


if __name__ == '__main__':
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-jobs', type=int)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'run.lock').open('a+b')
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit('Sequential exit worker already running')
    try:
        run(max_jobs=args.max_jobs)
    finally:
        lock.close()
