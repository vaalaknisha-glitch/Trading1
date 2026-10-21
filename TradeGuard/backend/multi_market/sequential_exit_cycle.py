"""Successor PAPER training cycles; always use the activated sequential teacher."""
import os
if __name__=='__main__':
    os.environ['OMP_NUM_THREADS']='2'
    os.environ['OPENBLAS_NUM_THREADS']='2'
import json
import time
from pathlib import Path
import numpy as np
from .config import HOME
from .paper_exit_router import write_json

# The audit must cover several days: on one day (13 entry times) differences of +-0.03 R were noise.
AUDIT_DAYS=3


def prepare_next(router):
    """Called by service only when no competing training process is running."""
    if not router.enabled or not router.activation or router.error:
        return None
    active=router.activation
    if router.control.get('pending_root')!=active['experiment']:
        pending=Path(router.control.get('pending_root','')).resolve()
        if pending.is_relative_to((HOME/'sequential_exit_cycles').resolve()) and not (pending/'summary.json').exists():
            path=pending/'progress.json'
            progress=json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
            if progress.get('state')!='ERROR':return pending
            # A failed cycle used to block every later retrain. Record it like a rejected candidate, return to the
            # active model and let a new cycle start once a further day of data exists (same rule as a rejection).
            try:data_end=float(pending.name.split('_')[0])
            except ValueError:data_end=time.time()
            rejected=dict(root=str(pending),data_end=data_end,rejected_at=time.time(),audit=progress.get('audit'),
                          reason='TRAINING_ERROR',error=progress.get('error'))
            write_json(pending/'rejected.json',rejected)
            router.control={**router.control,'pending_root':active['experiment'],'last_rejected':rejected}
            write_json(router.root/'control.json',router.control)
        else:
            return None
    old=json.loads((Path(active['experiment'])/'manifest.json').read_text(encoding='utf8'))
    # With the rule exit active the last AI model stays the training teacher.
    teacher=active.get('teacher_version',active['version'])
    bundle=router.policy(teacher).bundle
    cutoff=float(bundle['meta']['observed_until'])
    previous_end=max(s['end'] for s in old['sources'])
    audit_start=max(previous_end,cutoff+3*86400)
    required_end=audit_start+AUDIT_DAYS*86400+router.settings.max_hold_hours*3600
    rejected=router.control.get('last_rejected')
    if rejected and rejected.get('data_end'):
        # The last candidate was not better than the active model: retrain only after a further day of data.
        required_end=max(required_end,float(rejected['data_end'])+86400)
    files=sorted((HOME/'candles').glob('*.npy'))
    if not files:
        return None
    try:
        ends={p:float(np.load(p,mmap_mode='r')[-1,0]+60) for p in files}
        latest=max(ends.values())
    except (OSError,ValueError):
        return None
    write_json(router.root/'next_training.json',dict(state='COLLECTING',latest_candle_end=latest,
               required_candle_end=required_end,teacher_version=teacher,exit_mode=active.get('mode')))
    files=[p for p in files if ends[p]>=required_end]
    if len(files)<2:
        return None
    latest=min(ends[p] for p in files)
    root=HOME/'sequential_exit_cycles'/f'{int(latest)}_{teacher[:12]}'
    root.mkdir(parents=True,exist_ok=True)
    target=root/'teacher.joblib'
    if not target.exists():
        tmp=target.with_suffix('.tmp')
        tmp.write_bytes((router.root/'versions'/(teacher+'.joblib')).read_bytes())
        tmp.replace(target)
    inventory=root/'source_inventory.json'
    if not inventory.exists():
        write_json(inventory,dict(files=[p.name for p in files],previous_experiment_end=previous_end))
    router.control={**router.control,'pending_root':str(root)}
    write_json(router.root/'control.json',router.control)
    return root


if __name__=='__main__':
    import argparse,msvcrt
    from .sequential_exit_training import run
    parser=argparse.ArgumentParser();parser.add_argument('root');args=parser.parse_args()
    root=Path(args.root).resolve()
    if not root.is_relative_to((HOME/'sequential_exit_cycles').resolve()):
        raise SystemExit('Unexpected cycle directory')
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit('Sequential cycle already running')
    try:run(root=root)
    finally:lock.close()
