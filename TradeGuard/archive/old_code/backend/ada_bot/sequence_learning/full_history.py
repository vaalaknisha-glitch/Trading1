"""Isolated 168/243-feature historical comparison; no change to online workers."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='6'
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from . import data, runner
from ..night_search import read,write

HOME=data.HOME.parent/'full_history_v1'


def load_features(count):
    folder=Path(read(data.ROOT/'data/ada_bot/evolution/current.json')['folder'])
    manifest=read(folder/'features.json')
    names=manifest['features'][:count]
    if len(names)!=count or len(set(names))!=count or any(not n.startswith('f_') for n in names):
        raise ValueError('FEATURE_CONTRACT')
    with np.load(folder/'prepared.npz') as a:
        x=a['x'][:,:count].astype(np.float32)
        times=a['times'].copy();close=a['closes']
        y=data.targets(a['minutes'],times,close,a['x'][:,manifest['features'].index('f_5m_atr_fraction')]*close)
    if not np.all(np.diff(times)==300):raise ValueError('NONCONTIGUOUS_DATA')
    h=hashlib.sha256()
    for a in (times,x,y):h.update(a.tobytes())
    return times,x,y,names,h.hexdigest()


def work():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'comparison.json').exists():return
    started=time.monotonic()
    adapter_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # This process owns these imported dictionaries; existing workers are unaffected.
    data.PROTOCOL.update(version='ADA_FULL_HISTORY_V1',threads=6,adapter_sha256=adapter_hash)
    results={}
    try:
        for count in (168,243):
            write(HOME/'status.json',dict(stage='TRAINING',features=count,updated_at=time.time()))
            data.PROTOCOL['feature_set']=f'{count} causal prepared features; closed 5m/15m/1h'
            runner.load=lambda count=count:load_features(count)
            folder=HOME/str(count)
            runner.run(folder)
            results[str(count)]=read(folder/'summary.json')
        a,b=results['168'],results['243']
        for left,right in zip(a['blocks'],b['blocks']):
            assert left['train_range']==right['train_range'] and left['prediction_range']==right['prediction_range']
            assert left['trained_rows']==right['trained_rows'] and left['forecast_rows']==right['forecast_rows']
        rows=[]
        for left,right in zip(a['blocks'],b['blocks']):
            for x,y in zip(left['metrics'],right['metrics']):
                rows.append(dict(block=left['block'],horizon=x['horizon_minutes'],rows=x['rows'],
                    auc_168=x['auc'],auc_243=y['auc'],brier_168=x['brier'],brier_243=y['brier'],
                    baseline_brier=x['baseline_brier'],mae_168=x['mae_atr'],mae_243=y['mae_atr']))
        report=dict(range=a['range'],rows=a['rows'],threads=6,runtime_seconds=time.monotonic()-started,
            architecture='Same TCN hidden width/layers; input projection grows with feature count',
            budget='5 initial epochs + 2 epochs at each of two chronological updates, for each model',
            final_range=a['blocks'][-1]['prediction_range'],comparison=rows,
            limitations=['Same historical year was previously examined: retrospective comparison, not pristine holdout.',
                'No retuning after evaluation. Forecasts are not trading returns.',
                '243 includes confirmed structure and indicators, not a complete named-chart-pattern detector.',
                'No OI/orderbook/liquidations without genuine historical evidence.',
                'Six compute threads is a resource budget, not a guarantee of total-PC CPU percentage.'])
        write(HOME/'comparison.json',report)
        lines=['# Историческое обучение: 168 против 243 признаков','',
               '| Горизонт | AUC 168 | AUC 243 | Brier 168 | Brier 243 |',
               '|---|---:|---:|---:|---:|']
        for r in rows:
            if r['block']==3:lines.append(f"| {r['horizon']} мин | {r['auc_168']:.4f} | {r['auc_243']:.4f} | {r['brier_168']:.4f} | {r['brier_243']:.4f} |")
        lines+=['','Brier ниже — лучше. Это качество прогнозов, не прибыль.','',*report['limitations']]
        (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        write(HOME/'status.json',dict(stage='COMPLETE',updated_at=time.time(),runtime_seconds=report['runtime_seconds']))
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise


if __name__=='__main__':work()
