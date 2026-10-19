"""Read-only audit of frozen forecasts plus isolated internal-validation learning curves."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .full_history import load_features,HOME as FULL
from .data import PROTOCOL,fit_scaler,transform,mature_indices
from .model import initialize,predict
from .runner import train,model_hash,stamp,save_torch
from ..night_search import read,write

HOME=FULL.parent/'diagnostics_243_v1'
EPOCHS=12


def split(times,y):
    start=times[int(len(times)*.5)];end=times[int(len(times)*.6)]
    fit=mature_indices(times,y,start)
    val=np.flatnonzero((times>=start)&(times+21600<=end)&np.isfinite(y).all(axis=(1,2)))
    return fit,val


def describe(y,r,p,base):
    out=[]
    for j,h in enumerate(PROTOCOL['horizons_minutes']):
        truth=(y[:,j,0]>0).astype(float);prob=np.clip(p[:,j],1e-7,1-1e-7)
        error=np.abs(y[:,j]-r[:,j]);huber=np.where(error<1,.5*error**2,error-.5)
        buckets=[];ece=0.
        for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.01,.1)):
            mask=(prob>=lo)&(prob<hi if hi<.99999 else prob<=1)
            n=int(mask.sum());mp=float(prob[mask].mean()) if n else None;actual=float(truth[mask].mean()) if n else None
            if n:ece+=n/len(y)*abs(mp-actual)
            buckets.append(dict(low=float(lo),high=float(hi),count=n,predicted=mp,actual=actual))
        out.append(dict(horizon=h,n=len(y),up_rate=float(truth.mean()),
            auc=float(roc_auc_score(truth,prob)) if len(np.unique(truth))==2 else None,
            brier=float(np.mean((truth-prob)**2)),baseline_brier=float(np.mean((truth-base[j])**2)),
            bce=float(-np.mean(truth*np.log(prob)+(1-truth)*np.log(1-prob))),huber=float(huber.mean()),
            mae_atr=error.mean(0).tolist(),probability_std=float(prob.std()),
            probability_quantiles=np.quantile(prob,[.01,.1,.5,.9,.99]).tolist(),
            prediction_std=r[:,j].std(0).tolist(),actual_std=y[:,j].std(0).tolist(),
            extreme_fraction=float(((prob<=.1)|(prob>=.9)).mean()),ece=ece,buckets=buckets))
    return out


def groups(names):
    result={k:[] for k in ('price','volume','structure','trend','momentum','volatility')}
    for j,n in enumerate(names):
        if any(v in n for v in ('confirmed_','swing_','donchian_')):g='structure'
        elif any(v in n for v in ('ema','vwap')):g='trend'
        elif any(v in n for v in ('rsi','macd','adx')):g='momentum'
        elif 'bb_width' in n or 'atr_fraction' in n:g='volatility'
        elif any(v in n for v in ('rvol','trade_intensity','taker','delta','flow_balance','cmf','volume_zscore')):g='volume'
        else:g='price'
        result[g].append(j)
    return result


def shifted(x,columns,start,end,lag):
    out=x.copy();cols=columns+[j+x.shape[1]//2 for j in columns]
    out[start:end,cols]=np.roll(x[start:end,cols],lag,axis=0)
    return out


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'summary.json').exists():return
    started=time.monotonic();PROTOCOL['threads']=6
    def notify(s):write(HOME/'status.json',dict(**s,updated_at=time.time(),elapsed_seconds=time.monotonic()-started))
    notify(dict(stage='PREPARING'))
    times,raw,y,names,source_hash=load_features(243)
    fit,val=split(times,y);sample=fit[np.linspace(0,len(fit)-1,min(4096,len(fit)),dtype=int)]
    sources=['model_2.pt','scaler.npz','predictions_2.npz','protocol.json']
    def hashes():return {name:hashlib.sha256((FULL/'243'/name).read_bytes()).hexdigest() for name in sources}
    original_hashes=hashes()
    plan=dict(epochs=EPOCHS,seed=PROTOCOL['seed'],threads=6,source_hash=source_hash,
        code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        train=[stamp(times[fit[0]]),stamp(times[fit[-1]])],validation=[stamp(times[val[0]]),stamp(times[val[-1]])],
        maturity_end=stamp(times[val[-1]]+21600),criterion='minimum mean internal-validation Brier; diagnostic only',
        permutation_lags=[288,2016],training_samples=len(fit),validation_samples=len(val),original_hashes=original_hashes)
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('DIAGNOSTIC_PLAN_CHANGED')
    write(HOME/'plan.json',plan)
    # Audit the original frozen model on its last training range and SAVED final forecasts.
    notify(dict(stage='AUDIT'))
    with np.load(FULL/'243/scaler.npz') as sc:original_x=transform(raw,sc['median'],sc['scale'])
    original=initialize(original_x.shape[1]);original.load_state_dict(torch.load(FULL/'243/model_2.pt',weights_only=True)['weights'])
    freeze=read(FULL/'243/freeze_2.json')
    from datetime import datetime
    start,end=[datetime.fromisoformat(t).timestamp() for t in freeze['train_range']]
    oldfit=np.flatnonzero((times>=start)&(times<=end)&np.isfinite(y).all(axis=(1,2)))
    oldsample=oldfit[np.linspace(0,len(oldfit)-1,min(4096,len(oldfit)),dtype=int)]
    r,p=predict(original,original_x,oldsample);base=(y[oldfit,:,0]>0).mean(0)
    audit=dict(training_sample=describe(y[oldsample],r,p,base))
    with np.load(FULL/'243/predictions_2.npz') as a:
        idx=a['indices'];assert str(a['model_hash'])==model_hash(original)
        audit['saved_final']=describe(y[idx],a['predicted'],a['probability'],base)
    audit['input_clip_fraction_train']=float((np.abs(original_x[oldsample,:len(names)])>=20).mean())
    audit['input_clip_fraction_final']=float((np.abs(original_x[idx,:len(names)])>=20).mean())
    write(HOME/'original_audit.json',audit)
    del original_x,original
    median,scale=fit_scaler(raw,fit);x=transform(raw,median,scale)
    model=initialize(x.shape[1]);base=(y[fit,:,0]>0).mean(0);curves=[]
    for epoch in range(1,EPOCHS+1):
        path=HOME/f'epoch_{epoch:02d}.json'
        if path.exists():curves.append(read(path));continue
        train(model,x,y,fit,0,epoch,HOME,notify)
        notify(dict(stage='EVALUATING',epoch=epoch,epochs=EPOCHS))
        tr,tp=predict(model,x,sample);vr,vp=predict(model,x,val)
        row=dict(epoch=epoch,model_hash=model_hash(model),train=describe(y[sample],tr,tp,base),validation=describe(y[val],vr,vp,base))
        criterion=lambda z:np.mean([m['brier'] for m in z['validation']])
        if not curves or criterion(row)<min(criterion(c) for c in curves):
            save_torch(HOME/'best_internal.pt',dict(weights=model.state_dict(),epoch=epoch))
        write(path,row);curves.append(row)
    best=min(curves,key=lambda row:np.mean([m['brier'] for m in row['validation']]))
    model.load_state_dict(torch.load(HOME/'best_internal.pt',weights_only=True)['weights'])
    assert model_hash(model)==best['model_hash']
    importance={}
    for group,cols in groups(names).items():
        notify(dict(stage='GROUP_SENSITIVITY',group=group))
        shifts=[]
        for lag in plan['permutation_lags']:
            changed=shifted(x,cols,int(val[0])-47,int(val[-1])+1,lag)
            r,p=predict(model,changed,val);m=describe(y[val],r,p,base)
            shifts.append(dict(lag=lag,brier_delta=[a['brier']-b['brier'] for a,b in zip(m,best['validation'])],
                               auc_delta=[a['auc']-b['auc'] for a,b in zip(m,best['validation'])]))
        importance[group]=dict(feature_count=len(cols),shifts=shifts)
    assert hashes()==original_hashes
    result=dict(plan=plan,audit=audit,curves=curves,best_internal_epoch=best['epoch'],groups=importance,
        runtime_seconds=time.monotonic()-started,original_artifacts_unchanged=True,
        limitations=['Internal probe trains on first 50%, not the exact original 60% plus updates.',
          'Group shifts are out-of-distribution sensitivity, not causal feature value or retrained ablation.',
          'Correlated features and overlapping outcomes limit inference; one seed only.',
          'No refitting/calibration on final evaluation; original final year is previously researched.',
          'No promotion of diagnostic weights to online learning or trading.'])
    write(HOME/'summary.json',result)
    plot(result)
    report(result)
    notify(dict(stage='COMPLETE',best_epoch=best['epoch']))


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for j,h in enumerate(PROTOCOL['horizons_minutes']):
        for key,label in [('train','Train (fixed sample)'),('validation','Internal validation')]:
            axes[0,j].plot([c['epoch'] for c in s['curves']],[c[key][j]['brier'] for c in s['curves']],label=label)
            axes[1,j].plot([c['epoch'] for c in s['curves']],[c[key][j]['bce'] for c in s['curves']],label=label)
        axes[0,j].axhline(s['curves'][0]['validation'][j]['baseline_brier'],color='gray',linestyle='--',label='Constant baseline')
        axes[0,j].set_title(f'{h} minutes');axes[0,j].set_ylabel('Brier (lower better)');axes[1,j].set_ylabel('Log loss')
        for ax in axes[:,j]:ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(HOME/'learning_curves.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,m in zip(axes,s['audit']['saved_final']):
        b=[b for b in m['buckets'] if b['count']]
        ax.plot([0,1],[0,1],'--',color='gray');ax.plot([b['predicted'] for b in b],[b['actual'] for b in b],'o-')
        ax.set_title(f"{m['horizon']} min: original saved final");ax.set_xlabel('Mean forecast probability');ax.set_ylabel('Observed up frequency');ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(HOME/'calibration.png',dpi=140);plt.close(fig)


def report(s):
    rows=['# Диагностика нейросети: 243 признака','',f"Лучшая диагностическая эпоха по внутреннему Brier: {s['best_internal_epoch']} из {EPOCHS}. Это не замена рабочей модели.",
          '', '## Исходная модель: обучение и сохранённая итоговая проверка','',
          '| Горизонт | AUC обучение | AUC проверка | Brier обучение | Brier проверка | σ вероятностей на проверке |',
          '|---|---:|---:|---:|---:|---:|']
    for a,b in zip(s['audit']['training_sample'],s['audit']['saved_final']):
        rows.append(f"| {a['horizon']} мин | {a['auc']:.3f} | {b['auc']:.3f} | {a['brier']:.3f} | {b['brier']:.3f} | {b['probability_std']:.3f} |")
    rows+=['','![Кривые обучения](learning_curves.png)','','![Калибровка](calibration.png)','',
           'Групповая чувствительность: положительное изменение Brier после сдвига означает ухудшение. Это не доказательство, что удаление группы улучшит переобученную модель.','']
    for group,values in s['groups'].items():
        delta=np.mean([a['brier_delta'] for a in values['shifts']],axis=0)
        rows.append(f"- {group}: среднее изменение Brier 30м/2ч/6ч: {delta.round(5).tolist()}")
    rows+=['','## Ограничения','',*s['limitations']]
    (HOME/'report.md').write_text('\n'.join(rows),encoding='utf-8')


if __name__=='__main__':
    try:run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
