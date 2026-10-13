"""Fixed chronological learning experiment, resumable by epoch and prediction block."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, brier_score_loss
from ..night_search import write, read
from .data import HOME, PROTOCOL, load, signature, mature_indices, fit_scaler, transform
from .model import initialize, Sequences, objective, predict


def stamp(t): return datetime.fromtimestamp(float(t),timezone.utc).isoformat()


def save_torch(path, obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def model_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items(): h.update(name.encode()); h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def train(model,x,y,indices,block,epochs,home,notify):
    path=home/f'model_{block}.pt'
    optimizer=torch.optim.AdamW(model.parameters(),lr=PROTOCOL['learning_rate'],weight_decay=PROTOCOL['weight_decay'])
    done=0
    if path.exists():
        ck=torch.load(path,weights_only=True)
        model.load_state_dict(ck['weights']); optimizer.load_state_dict(ck['optimizer']); done=ck['epoch']
    for epoch in range(done,epochs):
        model.train()
        notify(dict(stage='TRAINING',block=block+1,epoch=epoch+1,epochs=epochs,training_rows=len(indices),batches_done=0))
        generator=torch.Generator().manual_seed(PROTOCOL['seed']+block*100+epoch)
        loader=torch.utils.data.DataLoader(Sequences(x,indices,y),batch_size=PROTOCOL['batch'],shuffle=True,generator=generator)
        total=0.; count=0
        for batch_number,(batch,target) in enumerate(loader,1):
            optimizer.zero_grad(); r,p=model(batch); loss=objective(r,p,target)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            total+=loss.item()*len(batch); count+=len(batch)
            if batch_number%50==0:
                notify(dict(stage='TRAINING',block=block+1,epoch=epoch+1,epochs=epochs,training_rows=len(indices),
                            batches_done=batch_number,batches_total=len(loader),loss=total/count))
        save_torch(path,dict(weights=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1))
        notify(dict(stage='TRAINING',block=block+1,epoch=epoch+1,epochs=epochs,loss=total/count,training_rows=len(indices)))
    return model


def metrics(y,r,p,reference,base_p):
    result=[]
    for j,h in enumerate(PROTOCOL['horizons_minutes']):
        actual=(y[:,j,0]>0).astype(int); prob=p[:,j]
        buckets=[]
        for lo,hi in zip([0,.3,.4,.5,.6,.7,.8],[.3,.4,.5,.6,.7,.8,1.00001]):
            m=(prob>=lo)&(prob<hi)
            buckets.append(dict(low=lo,high=min(hi,1),count=int(m.sum()),predicted=float(prob[m].mean()) if m.any() else None,
                                actual=float(actual[m].mean()) if m.any() else None))
        result.append(dict(horizon_minutes=h,rows=len(y),actual_up_rate=float(actual.mean()),
            auc=float(roc_auc_score(actual,prob)) if len(np.unique(actual))==2 else None,
            brier=float(brier_score_loss(actual,prob)),baseline_brier=float(np.mean((actual-base_p[j])**2)),
            mae_atr=np.abs(y[:,j]-r[:,j]).mean(0).tolist(),
            baseline_mae_atr=np.abs(y[:,j]-reference[j]).mean(0).tolist(),buckets=buckets))
    return result


def run(home=HOME):
    home.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(home/'run.lock').open('a+b'); lock.seek(0)
    if not lock.read(1): lock.write(b'0'); lock.flush()
    lock.seek(0)
    try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError: print('Already running',flush=True); return
    started=time.monotonic()
    def notify(s):
        s.update(updated_at=time.time(),elapsed_seconds=time.monotonic()-started)
        write(home/'status.json',s); print(json.dumps(s),flush=True)
    if (home/'summary.json').exists():
        notify(dict(stage='COMPLETE',message='Existing completed experiment; not retrained')); return
    notify(dict(stage='PREPARING'))
    times,raw,y,names,data_hash=load()
    code=hashlib.sha256()
    for name in ('data.py','model.py','runner.py'): code.update(Path(__file__).with_name(name).read_bytes())
    contract=dict(protocol=PROTOCOL,source_hash=data_hash,code_hash=code.hexdigest(),features=names,
                  torch_version=str(torch.__version__),range=[stamp(times[0]),stamp(times[-1])])
    if (home/'protocol.json').exists() and read(home/'protocol.json')!=contract:
        raise ValueError('FROZEN_EXPERIMENT_CHANGED; use a separate version, not a silent rerun')
    write(home/'protocol.json',contract)
    boundaries=[times[int(len(times)*q)] if q<1 else times[-1]+300 for q in PROTOCOL['split']]
    initial=mature_indices(times,y,boundaries[0])
    median,scale=fit_scaler(raw,initial); x=transform(raw,median,scale)
    np.savez(home/'scaler.npz',median=median,scale=scale)
    model=initialize(x.shape[1]); all_results=[]
    for block,(start,end) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        since=None if block==0 else start-PROTOCOL['update_memory_days']*86400
        fit=mature_indices(times,y,start,since)
        assert times[fit[-1]]+21600<=start
        indices=np.flatnonzero((times>=start)&(times<end)&np.isfinite(y).all(axis=(1,2)))
        epochs=PROTOCOL['initial_epochs'] if block==0 else PROTOCOL['update_epochs']
        model=train(model,x,y,fit,block,epochs,home,notify)
        mh=model_hash(model)
        frozen=dict(model_hash=mh,block=block+1,train_range=[stamp(times[fit[0]]),stamp(times[fit[-1]])],
            training_labels_available_by=stamp(times[fit[-1]]+21600),prediction_range=[stamp(times[indices[0]]),stamp(times[indices[-1]])],
            trained_rows=len(fit),forecast_rows=len(indices),final_locked=block==2)
        write(home/f'freeze_{block}.json',frozen)
        path=home/f'predictions_{block}.npz'
        # Predictions persisted before evaluation. Resume reads the exact same forecasts.
        if not path.exists():
            notify(dict(stage='PREDICTING',block=block+1,model_hash=mh,rows=len(indices)))
            r,p=predict(model,x,indices)
            frozen_model=initialize(x.shape[1])
            frozen_model.load_state_dict(torch.load(home/'model_0.pt',weights_only=True)['weights'])
            fr,fp=(r,p) if block==0 else predict(frozen_model,x,indices)
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f: np.savez_compressed(f,times=times[indices],indices=indices,predicted=r,probability=p,
                                                        frozen_predicted=fr,frozen_probability=fp,model_hash=mh)
            tmp.replace(path)
        with np.load(path) as forecasts:
            if str(forecasts['model_hash'])!=mh or not np.array_equal(forecasts['indices'],indices): raise ValueError('PREDICTION_CHECKPOINT_MISMATCH')
            reference=np.median(y[fit],axis=0); base_p=(y[fit,:,0]>0).mean(0)
            result=dict(**frozen,metrics=metrics(y[indices],forecasts['predicted'],forecasts['probability'],reference,base_p),
                initial_model_metrics=metrics(y[indices],forecasts['frozen_predicted'],forecasts['frozen_probability'],reference,base_p))
        write(home/f'metrics_{block}.json',result); all_results.append(result)
        notify(dict(stage='BLOCK_COMPLETE',block=block+1,model_hash=mh))
    summary=dict(protocol=PROTOCOL,source_hash=data_hash,range=contract['range'],rows=len(times),
        feature_count=len(names),missing_fraction={n:float((~np.isfinite(raw[:,j])).mean()) for j,n in enumerate(names)},
        blocks=all_results,runtime_seconds=time.monotonic()-started,
        limitations=['Historical year was used in previous research: not a pristine research holdout.',
          'Overlapping 6h outcomes are dependent; row count is not independent sample count.',
          'Raw sigmoid probabilities are not externally calibrated.',
          'Forecast quality only: no trades, fees, stops, capital or profitability inferred.',
          'No live self-update daemon yet; updates here follow historical event-time maturity.',
          'No orderbook/OI/liquidations; formal chart-pattern ablation is a later separate experiment.'])
    write(home/'summary.json',summary)
    lines=['# ADA — обучение по последовательностям','',
      'Модель учится обновлением весов, без перебора правил входа. Историческое последовательное испытание; не торговый робот.',
      '',f"Период: {contract['range']}. Признаков: {len(names)}. Контекст: 48 свечей 5m.",
      '', '| Этап | Горизонт | AUC | Brier | Базовый Brier | Brier без дообучения |', '|---|---:|---:|---:|---:|---:|']
    for b in all_results:
        for m,f in zip(b['metrics'],b['initial_model_metrics']):
            lines.append(f"| {b['block']} | {m['horizon_minutes']} мин | {m['auc']:.4f} | {m['brier']:.4f} | {m['baseline_brier']:.4f} | {f['brier']:.4f} |")
    lines+=['','Brier: меньше лучше. AUC 0,5 — отсутствие ранжирующей способности. Не доказательство прибыльности.',
            '', 'Последние 20% не используются для обучения. Все метки обучающих примеров созрели до начала следующего этапа.',
            '', 'Полные ошибки прогнозов в ATR, интервалы вероятностей и границы этапов: summary.json.']
    (home/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    notify(dict(stage='COMPLETE',blocks=3,summary=str(home/'summary.json')))


if __name__=='__main__':
    try: run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',message=str(exc),updated_at=time.time()))
        raise
