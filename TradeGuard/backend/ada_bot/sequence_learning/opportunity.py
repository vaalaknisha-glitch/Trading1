"""Isolated, fixed-contract LONG first-passage classification experiment."""
import hashlib
from pathlib import Path
import time
from . import regularized as reg
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from .data import ROOT, PROTOCOL, fit_scaler, transform
from .model import predict
from .runner import stamp, model_hash
from ..night_search import read, write

HOME = reg.HOME.parent/'opportunity_243_v1'
CONTRACT = dict(version='ADA_LONG_OPPORTUNITY_V1', horizons_minutes=[30,120,360],
    favorable_atr=2., adverse_atr=1., fee_each=.0005, slippage_each=.0002,
    reference='closed 5m close; future 1m bars start at that timestamp',
    good='upper barrier reached strictly before lower barrier within horizon',
    upper='reference + favorable_atr * current_ATR + reference * roundtrip_cost',
    lower='reference - adverse_atr * current_ATR',
    simultaneous='adverse first; not GOOD', timeout='not GOOD; retained as TIMEOUT',
    missing='entire horizon must have contiguous valid minute OHLC; otherwise unavailable',
    training='classification BCE only; no regression head used',
    config=dict(dropout=.2,weight_decay=.01), model_selection='best internal-validation epoch only',
    deployment=False)


def labels(minutes, times, close, atr, contract=CONTRACT):
    """All future access is confined here. Status: 1 GOOD, 0 ADVERSE, 2 TIMEOUT, 3 AMBIGUOUS, -1 MISSING."""
    y=np.full((len(times),3,3),np.nan,dtype=np.float32)
    status=np.full((len(times),3),-1,dtype=np.int8)
    first=np.full((len(times),3),np.nan,dtype=np.float32)
    mt=minutes[:,0];start=np.searchsorted(mt,times)
    cost=2*(contract['fee_each']+contract['slippage_each'])
    upper=close+contract['favorable_atr']*atr+close*cost
    lower=close-contract['adverse_atr']*atr
    for j,h in enumerate(contract['horizons_minutes']):
        valid=(start+h<=len(mt)) & np.isfinite(atr) & (atr>0) & np.isfinite(close)
        candidates=np.flatnonzero(valid)
        for offset in range(0,len(candidates),4096):
            rows=candidates[offset:offset+4096];ii=start[rows,None]+np.arange(h)
            contiguous=np.all(mt[ii]==times[rows,None]+60*np.arange(h),axis=1)
            bars=minutes[ii,1:5]
            quality=np.isfinite(bars).all(axis=(1,2)) & (bars>0).all(axis=(1,2))
            quality &= ((bars[:,:,1]>=bars[:,:,0]) & (bars[:,:,1]>=bars[:,:,3]) &
                        (bars[:,:,2]<=bars[:,:,0]) & (bars[:,:,2]<=bars[:,:,3])).all(axis=1)
            rows=rows[contiguous & quality];ii=start[rows,None]+np.arange(h)
            up=minutes[ii,2]>=upper[rows,None];down=minutes[ii,3]<=lower[rows,None]
            tu=np.where(up.any(1),up.argmax(1),h);td=np.where(down.any(1),down.argmax(1),h)
            good=tu<td;ambiguous=(tu==td)&(tu<h);timeout=(tu==h)&(td==h)
            state=np.where(good,1,np.where(ambiguous,3,np.where(timeout,2,0)))
            status[rows,j]=state
            first[rows,j]=np.where(timeout,np.nan,np.minimum(tu,td)+1)
            # Compatibility tensor: signed class in slot 0; unused regression slots 1/2 are zero.
            y[rows,j,:]=0;y[rows,j,0]=np.where(good,1,-1)
    return y,status,first


def load():
    folder=Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
    names=read(folder/'features.json')['features']
    if len(names)!=243 or any(not n.startswith('f_') for n in names):raise ValueError('FEATURE_CONTRACT')
    with np.load(folder/'prepared.npz') as a:
        times=a['times'].copy();x=a['x'].astype(np.float32);close=a['closes']
        atr=x[:,names.index('f_5m_atr_fraction')]*close
        y,status,first=labels(a['minutes'],times,close,atr)
    if not np.all(np.diff(times)==300):raise ValueError('NONCONTIGUOUS_FEATURES')
    digest=hashlib.sha256()
    for v in (times,x,y,status):digest.update(v.tobytes())
    return times,x,y,status,first,names,digest.hexdigest()


def classification_loss(unused_regression,logits,y):
    return torch.nn.functional.binary_cross_entropy_with_logits(logits,(y[:,:,0]>0).float())


def metrics(y,p,base):
    out=[]
    for j,h in enumerate(CONTRACT['horizons_minutes']):
        truth=y[:,j,0]>0;prob=p[:,j];rate=float(truth.mean());ece=0.
        def group(mask,label):
            n=int(mask.sum());actual=float(truth[mask].mean()) if n else None
            return dict(bucket=label,count=n,predicted=float(prob[mask].mean()) if n else None,
                        good_rate=actual,lift=actual/rate if n and rate else None)
        buckets=[]
        for k in range(10):
            m=(prob>=k/10)&(prob<(k+1)/10 if k<9 else prob<=1)
            row=group(m,f'{k*10}-{(k+1)*10}%');buckets.append(row)
            if row['count']:ece+=row['count']/len(y)*abs(row['predicted']-row['good_rate'])
        top=[];order=np.argsort(-prob,kind='stable')
        for fraction in (.1,.05,.02,.01):
            mask=np.zeros(len(y),bool);mask[order[:max(1,int(np.ceil(len(y)*fraction)))]]=True
            row=group(mask,f'top {fraction:.0%}')
            row['tied_at_cutoff']=bool(len(np.unique(prob))==1)
            top.append(row)
        out.append(dict(horizon_minutes=h,count=len(y),good_rate=rate,
            auc=float(roc_auc_score(truth,prob)) if 0<rate<1 else None,
            pr_auc=float(average_precision_score(truth,prob)) if rate else None,
            brier=float(np.mean((prob-truth)**2)),constant_brier=float(np.mean((base[j]-truth)**2)),
            ece=ece,buckets=buckets,above70=group(prob>=.7,'>=70%'),top=top))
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
    started=time.monotonic();torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    def notify(s):write(HOME/'status.json',dict(**s,updated_at=time.time(),elapsed_seconds=time.monotonic()-started))
    notify(dict(stage='PREPARING'))
    times,raw,y,status,first,names,source=load();idx=reg.splits(times,y)
    code_files=[Path(__file__),Path(reg.__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('data.py')]
    plan=dict(contract=CONTRACT,training_settings=reg.SETTINGS,network={k:PROTOCOL[k] for k in ('sequence','hidden','dilations','kernel','batch','learning_rate')},source_hash=source,
              code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
              range=[stamp(times[0]),stamp(times[-1])],rows=len(times),features=names,
              ranges={k:[stamp(times[v[0]]),stamp(times[v[-1]])] for k,v in idx.items()},
              sizes={k:len(v) for k,v in idx.items()})
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('FROZEN_PLAN_CHANGED')
    write(HOME/'plan.json',plan)
    np.savez_compressed(HOME/'labels.npz',times=times,status=status,first_event_minute=first)
    median,scale=fit_scaler(raw,idx['fit']);x=transform(raw,median,scale)
    np.savez(HOME/'scaler.npz',median=median,scale=scale)
    # Only this offline process uses the experiment output directory. No shared file/model is replaced.
    old_home=reg.HOME
    try:
        reg.HOME=HOME
        model,selection=reg.fit_candidate('model',CONTRACT['config'],x,y,idx,notify,classification_loss)
    finally:reg.HOME=old_home
    write(HOME/'frozen_selection.json',selection)
    notify(dict(stage='CALIBRATING'))
    _,cp=predict(model,x,idx['calibration']);params=reg.calibrate_fit(cp,y[idx['calibration']])
    write(HOME/'calibrator.json',params)
    base=(y[idx['calibration'],:,0]>0).mean(0);result={}
    for period in ('confirmation','final'):
        notify(dict(stage='EVALUATING',period=period));ii=idx[period];path=HOME/(period+'.npz')
        if path.exists():
            with np.load(path) as a:
                assert np.array_equal(a['times'],times[ii]) and str(a['model_hash'])==model_hash(model)
                p=a['raw_probability'];q=a['calibrated_probability']
        else:
            _,p=predict(model,x,ii);q=reg.calibrate(p,params)
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],model_hash=model_hash(model),raw_probability=p,calibrated_probability=q)
            temp.replace(path)
        result[period]=dict(raw=metrics(y[ii],p,base),calibrated=metrics(y[ii],q,base),
                           versus_constant=reg.paired_ci(times[ii],y[ii,:,0]>0,q,base))
    counts={k:{str(h):{label:int(np.sum(status[v,j]==code)) for code,label in
            ((1,'GOOD'),(0,'ADVERSE'),(2,'TIMEOUT'),(3,'AMBIGUOUS'))}
            for j,h in enumerate(CONTRACT['horizons_minutes'])} for k,v in idx.items()}
    summary=dict(plan=plan,selection=selection,calibrator=params,counts=counts,results=result,
                 missing_labels=(status==-1).sum(0).tolist(),runtime_seconds=time.monotonic()-started,
                 limitations=['Previously examined year: retrospective research, not pristine holdout.',
                    'Overlapping examples are dependent; day bootstrap is approximate.',
                    'Fixed cost assumption, no historical spread/funding, fills or account simulation.',
                    'One seed and one predefined model configuration; no label threshold search.',
                    'LONG labels only. Forecasts are not a trading policy or realized returns.',
                    'Online learning, PAPER and real trading remain unchanged.'])
    lines=['# Обучение распознаванию LONG-возможностей','',
        'Цель: +2 ATR плюс 0,14% модельных издержек раньше −1 ATR. ATR фиксируется в момент прогноза.',
        'Горизонты 30 минут, 2 и 6 часов. Это учебные метки, не торговые стопы или прибыль сделок.',
        'Неудачи и тайм-ауты сохранены; двойное касание в минуте считается неуспехом.',
        f"Лучшая эпоха: {selection['best_epoch']}; выполнено {selection['epochs_run']}.",'',
        '| Горизонт | GOOD | AUC | PR AUC | Brier | Постоянный прогноз | Top 10% GOOD / lift | ≥70% число / GOOD |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    for r in result['final']['calibrated']:
        t=r['top'][0];b=r['above70']
        lines.append(f"| {r['horizon_minutes']} мин | {r['good_rate']:.2%} | {r['auc']:.4f} | {r['pr_auc']:.4f} | {r['brier']:.4f} | {r['constant_brier']:.4f} | {t['good_rate']:.2%} / {t['lift']:.2f} | {b['count']} / {b['good_rate']} |")
    lines+=['','Все фиксированные корзины и top 10/5/2/1% — в summary.json.',
            'Год уже исследовался ранее; это не независимое доказательство будущей эффективности.',*summary['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    write(HOME/'summary.json',summary);notify(dict(stage='COMPLETE'))


if __name__=='__main__':
    try:run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
