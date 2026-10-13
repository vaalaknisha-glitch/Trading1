"""Frozen copy of the current online forecaster, evaluated retrospectively for one year."""
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from . import data
from .model import initialize,predict
from .runner import model_hash,stamp
from .diagnostics import describe
from ..night_search import read,write

HOME=data.HOME.parent/'current_year_audit'
LIVE=data.HOME.parent/'continuous_v1'


def copy_frozen(source,destination):
    blob=source.read_bytes();digest=hashlib.sha256(blob).hexdigest()
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest()!=digest:raise ValueError('SNAPSHOT_CHANGED')
    else:
        temporary=destination.with_suffix(destination.suffix+'.tmp');temporary.write_bytes(blob);temporary.replace(destination)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise ValueError('SOURCE_CHANGED_DURING_COPY')
    return digest


def metrics(y,r,p):
    result=describe(y,r,p,np.full(3,.5))
    for j,row in enumerate(result):
        truth=y[:,j,0]>0
        row.update(direction_accuracy=float(np.mean((p[:,j]>=.5)==truth)),
                   always_up_accuracy=float(truth.mean()),always_down_accuracy=float((~truth).mean()))
    return result


def run():
    began=time.monotonic();state=read(LIVE/'state.json')
    source=(LIVE/state['checkpoint']).resolve()
    if not source.is_relative_to(LIVE.resolve()):raise ValueError('CHECKPOINT_PATH')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    folder=HOME/f"v{state['version']}_{source_hash[:12]}";folder.mkdir(parents=True,exist_ok=True)
    write(HOME/'latest.json',dict(folder=str(folder),version=state['version']))
    if (folder/'summary.json').exists():return
    write(folder/'status.json',dict(stage='SNAPSHOTTING',updated_at=time.time()))
    sources={}
    for name,path in [('checkpoint.pt',source),('reference.pt',data.HOME/'model_2.pt'),
                      ('scaler.npz',data.HOME/'scaler.npz'),('protocol.json',data.HOME/'protocol.json')]:
        sources[str(path)]=copy_frozen(path,folder/name)
    write(folder/'online_state_at_snapshot.json',state)
    times,raw,y,names,source_data=data.load()
    if names!=read(folder/'protocol.json')['features']:raise ValueError('FEATURE_CONTRACT')
    with np.load(folder/'scaler.npz') as sc:x=data.transform(raw,sc['median'],sc['scale'])
    ii=data.mature_indices(times,y,times[-1])
    old_final_start=times[int(len(times)*.8)]
    masks=dict(full_year=np.ones(len(ii),bool),early_80pct=times[ii]<old_final_start,
               original_final_20pct=times[ii]>=old_final_start)
    plan=dict(snapshot=state,source_files=sources,data_hash=source_data,features=len(names),threads=4,
        range=[stamp(times[0]),stamp(times[-1])],evaluated_range=[stamp(times[ii[0]]),stamp(times[ii[-1]])],rows=len(ii),
        code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        method='Frozen current weights; no historical retraining or order simulation',
        contamination='Early 80% overlaps original training. Current model also learned post-year data; even old final 20% is retrospective for this current snapshot, not a contemporaneous OOS test.')
    if (folder/'plan.json').exists() and read(folder/'plan.json')!=plan:raise ValueError('PLAN_CHANGED')
    write(folder/'plan.json',plan)
    data.PROTOCOL['threads']=4;torch.use_deterministic_algorithms(True)
    result={};monthly={}
    for label,file in [('current','checkpoint.pt'),('original_reference','reference.pt')]:
        write(folder/'status.json',dict(stage='PREDICTING',model=label,updated_at=time.time()))
        model=initialize(x.shape[1]);model.load_state_dict(torch.load(folder/file,weights_only=True)['weights'])
        before=model_hash(model);path=folder/(label+'_predictions.npz')
        if path.exists():
            with np.load(path) as a:
                if not np.array_equal(a['times'],times[ii]) or str(a['model_hash'])!=before:raise ValueError('PREDICTIONS_CHANGED')
                r,p=a['regression'],a['probability']
        else:
            r,p=predict(model,x,ii);temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],regression=r,probability=p,model_hash=before)
            temp.replace(path)
        if model_hash(model)!=before:raise ValueError('INFERENCE_MUTATED_WEIGHTS')
        result[label]=dict(model_hash=before,periods={key:metrics(y[ii][mask],r[mask],p[mask]) for key,mask in masks.items()})
        month=times[ii].astype('datetime64[s]').astype('datetime64[M]').astype(str)
        monthly[label]={m:metrics(y[ii][month==m],r[month==m],p[month==m]) for m in np.unique(month)}
    if sources!={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources}:
        raise ValueError('IMMUTABLE_INPUT_CHANGED')
    online=read(LIVE/'status.json')
    summary=dict(plan=plan,results=result,monthly=monthly,runtime_seconds=time.monotonic()-began,
        immutable_sources_unchanged=True,online_after=dict(stage=online['stage'],updated_at=online['updated_at'],version=online['version']),
        limitations=[plan['contamination'],'Probabilities mean future close above reference close, not profitable trades.',
            'No fees, stop/TP or trading PnL are modeled here. Fixed snapshot, no learning in the replay.',
            'Overlapping observations; monthly metrics descriptive, not independent replications.',
            'Original online process, database and weights are not modified.'])
    lines=['# Текущая онлайн-модель на годовой истории','',
        f"Копия версии {state['version']}; {len(ii)} прогнозов. Онлайн-процесс не останавливался.",
        'Это ретроспективная диагностика текущих весов. История частично участвовала в обучении, а текущие веса дополнительно обучались после конца года.',
        '', '| Участок | Горизонт | AUC | Точность направления | Всегда рост | Brier |',
        '|---|---|---:|---:|---:|---:|']
    for period,rows in result['current']['periods'].items():
        for row in rows:
            lines.append(f"| {period} | {row['horizon']} мин | {row['auc']:.4f} | {row['direction_accuracy']:.2%} | {row['always_up_accuracy']:.2%} | {row['brier']:.4f} |")
    lines+=['','Brier: меньше лучше; постоянный прогноз 50/50 даёт 0,25. Полный год нельзя выдавать за независимую проверку.',
            'Сравнение с исходной моделью до онлайн-дообучения и результаты по месяцам — в summary.json.',*summary['limitations']]
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    write(folder/'summary.json',summary);write(folder/'status.json',dict(stage='COMPLETE',updated_at=time.time(),elapsed_seconds=time.monotonic()-began))


if __name__=='__main__':run()
