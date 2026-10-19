"""Frozen two-arm regularization/early-stop experiment with separate calibration."""
import hashlib
import time
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from .full_history import load_features,HOME as FULL
from .data import PROTOCOL,fit_scaler,transform,mature_indices
from .model import TCN,Sequences,predict,objective
from .runner import model_hash,save_torch,stamp
from .diagnostics import describe
from ..night_search import read,write

HOME=FULL.parent/'regularized_243_v1'
CONFIGS={'control':dict(dropout=0.,weight_decay=.0001),
         'regularized':dict(dropout=.2,weight_decay=.01)}
SETTINGS=dict(max_epochs=12,patience=2,minimum_improvement=.0001,seed=101002,threads=6,
              selection='mean internal-validation Brier',calibration='positive-slope sigmoid; calibration block only',
              calibration_penalty=.001,bootstrap_days=500)


class RegularizedTCN(TCN):
    def __init__(self,features,dropout):
        super().__init__(features);self.drop=torch.nn.Dropout(dropout)
    def forward(self,x):
        x=self.drop(torch.relu(self.project(x)))
        for block in self.blocks:x=self.drop(block(x))
        z=self.head(x[:,:,-1]);r=z[:,:9].reshape(-1,3,3)
        return torch.cat([r[:,:,:1],torch.nn.functional.softplus(r[:,:,1:])],dim=2),z[:,9:]


def splits(times,y):
    edges=[times[int(len(times)*q)] for q in (.5,.6,.7,.8)]
    fit=mature_indices(times,y,edges[0]);valid=np.isfinite(y).all(axis=(1,2))
    def part(lo,hi):return np.flatnonzero((times>=lo)&(times+21600<=hi)&valid)
    return dict(fit=fit,validation=part(edges[0],edges[1]),calibration=part(edges[1],edges[2]),
                confirmation=part(edges[2],edges[3]),final=part(edges[3],times[-1]))


def logits(p):return np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))


def calibrate_fit(p,y):
    params=[]
    for j in range(p.shape[1]):
        z=logits(p[:,j]);target=(y[:,j,0]>0).astype(float)
        def fun(theta):
            a,b=theta;v=a*z+b
            loss=np.mean(np.logaddexp(0,v)-target*v)+SETTINGS['calibration_penalty']*a*a
            error=expit(v)-target
            return loss,np.array([np.mean(error*z)+2*SETTINGS['calibration_penalty']*a,np.mean(error)])
        result=minimize(fun,[1.,0.],jac=True,bounds=[(0.,10.),(-10.,10.)],method='L-BFGS-B')
        if not result.success:raise ValueError('CALIBRATION_FAILED: '+result.message)
        params.append(result.x.tolist())
    return params


def calibrate(p,params):
    return np.column_stack([expit(a*logits(p[:,j])+b) for j,(a,b) in enumerate(params)])


def fit_candidate(name,cfg,x,y,indices,notify,loss_fn=objective):
    folder=HOME/name;folder.mkdir(exist_ok=True)
    torch.manual_seed(SETTINGS['seed']);model=RegularizedTCN(x.shape[1],cfg['dropout'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=PROTOCOL['learning_rate'],weight_decay=cfg['weight_decay'])
    curves=[];best=float('inf');best_epoch=0;stale=0;start=0
    path=folder/'last.pt'
    if path.exists():
        ck=torch.load(path,weights_only=True);model.load_state_dict(ck['weights']);optimizer.load_state_dict(ck['optimizer'])
        start=ck['epoch'];best=ck['best'];best_epoch=ck['best_epoch'];stale=ck['stale'];curves=ck['curves']
    base=(y[indices['fit'],:,0]>0).mean(0)
    for epoch in range(start,SETTINGS['max_epochs']):
        if stale>=SETTINGS['patience']:break
        torch.manual_seed(SETTINGS['seed']+epoch)
        g=torch.Generator().manual_seed(SETTINGS['seed']+epoch)
        batches=torch.utils.data.DataLoader(Sequences(x,indices['fit'],y),batch_size=PROTOCOL['batch'],shuffle=True,generator=g)
        model.train();loss_sum=0.;count=0
        notify(dict(stage='TRAINING',candidate=name,epoch=epoch+1))
        for batch,target in batches:
            optimizer.zero_grad();r,p=model(batch);loss=loss_fn(r,p,target);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            loss_sum+=loss.item()*len(batch);count+=len(batch)
        r,p=predict(model,x,indices['validation']);metrics=describe(y[indices['validation']],r,p,base)
        score=float(np.mean([m['brier'] for m in metrics]))
        row=dict(epoch=epoch+1,training_objective=loss_sum/count,validation=metrics,score=score);curves.append(row)
        if score<best-SETTINGS['minimum_improvement']:
            best=score;best_epoch=epoch+1;stale=0
            save_torch(folder/'best.pt',dict(weights=model.state_dict(),epoch=best_epoch))
        else:stale+=1
        save_torch(path,dict(weights=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,
                            best=best,best_epoch=best_epoch,stale=stale,curves=curves))
        write(folder/'curves.json',curves)
    model.load_state_dict(torch.load(folder/'best.pt',weights_only=True)['weights'])
    result=dict(config=cfg,best_epoch=best_epoch,epochs_run=len(curves),validation_brier=best,model_hash=model_hash(model))
    write(folder/'selection.json',result)
    return model,result


def paired_ci(times,truth,prob,baseline):
    days=np.unique(times//86400);rows=[];rng=np.random.default_rng(SETTINGS['seed'])
    count=np.array([np.sum(times//86400==day) for day in days])
    draws=rng.integers(0,len(days),size=(SETTINGS['bootstrap_days'],len(days)))
    for j in range(3):
        delta=(prob[:,j]-truth[:,j])**2-(baseline[j]-truth[:,j])**2
        sums=np.array([delta[times//86400==day].sum() for day in days])
        estimates=sums[draws].sum(1)/count[draws].sum(1)
        rows.append(dict(delta_brier=float(delta.mean()),interval95=np.quantile(estimates,[.025,.975]).tolist()))
    return rows


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'summary.json').exists():return
    began=time.monotonic();torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    def notify(s):write(HOME/'status.json',dict(**s,updated_at=time.time(),elapsed_seconds=time.monotonic()-began))
    notify(dict(stage='PREPARING'))
    times,raw,y,names,source_hash=load_features(243);idx=splits(times,y)
    plan=dict(settings=SETTINGS,candidates=CONFIGS,source_hash=source_hash,
              ranges={k:[stamp(times[v[0]]),stamp(times[v[-1]])] for k,v in idx.items()},
              sizes={k:len(v) for k,v in idx.items()},
              code_hash=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
              caveat='Historical year and final period already examined: retrospective experiment, no pristine new holdout.')
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('FROZEN_PLAN_CHANGED')
    write(HOME/'plan.json',plan)
    median,scale=fit_scaler(raw,idx['fit']);x=transform(raw,median,scale)
    np.savez(HOME/'scaler.npz',median=median,scale=scale)
    models={};selections={}
    for name,cfg in CONFIGS.items():models[name],selections[name]=fit_candidate(name,cfg,x,y,idx,notify)
    chosen=min(selections,key=lambda n:selections[n]['validation_brier'])
    # Chosen before calibration, confirmation and final evaluation.
    write(HOME/'frozen_selection.json',dict(chosen=chosen,candidates=selections,selected_by='internal validation only'))
    base=(y[idx['calibration'],:,0]>0).mean(0);results={}
    for name,model in models.items():
        folder=HOME/name;notify(dict(stage='CALIBRATING',candidate=name))
        _,cp=predict(model,x,idx['calibration']);params=calibrate_fit(cp,y[idx['calibration']]);write(folder/'calibrator.json',params)
        result=dict(**selections[name],calibrator=params,periods={})
        for period in ('confirmation','final'):
            notify(dict(stage='EVALUATING',candidate=name,period=period));ii=idx[period];path=folder/(period+'.npz')
            if path.exists():
                with np.load(path) as a:
                    assert np.array_equal(a['times'],times[ii]) and str(a['model_hash'])==model_hash(model)
                    r,p,cal=a['regression'],a['raw_probability'],a['calibrated_probability']
            else:
                r,p=predict(model,x,ii);cal=calibrate(p,params)
                temp=path.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],model_hash=model_hash(model),regression=r,raw_probability=p,calibrated_probability=cal)
                temp.replace(path)
            result['periods'][period]=dict(raw=describe(y[ii],r,p,base),calibrated=describe(y[ii],r,cal,base),
                versus_constant=paired_ci(times[ii],y[ii,:,0]>0,cal,base))
        results[name]=result;write(folder/'metrics.json',result)
    summary=dict(plan=plan,selected=chosen,results=results,baseline_calibration_up_rate=base.tolist(),runtime_seconds=time.monotonic()-began,
        limitations=['One seed, correlated overlapping examples; day-bootstrap intervals are approximate.',
                     'Regularization tested at two predefined settings, no parameter grid.',
                     'Positive-slope calibration cannot create ranking skill; zero slope gives constant probability.',
                     'Diagnostic and historical results do not prove trading profitability.',
                     'No modification of online models or real/PAPER execution.'])
    write(HOME/'summary.json',summary)
    lines=['# Регуляризация, ранняя остановка и отдельная калибровка','',f'По внутренней проверке выбран: {chosen}.','',
           '| Модель | Горизонт | AUC до / после | Brier до / после | Постоянный прогноз |','|---|---|---:|---:|---:|']
    for name,r in results.items():
        for a,b in zip(r['periods']['final']['raw'],r['periods']['final']['calibrated']):
            lines.append(f"| {name} | {a['horizon']} мин | {a['auc']:.4f} / {b['auc']:.4f} | {a['brier']:.4f} / {b['brier']:.4f} | {b['baseline_brier']:.4f} |")
    lines+=['','Постоянная вероятность оценена только на калибровочном отрезке. Меньший Brier лучше.','',plan['caveat'],*summary['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    notify(dict(stage='COMPLETE',selected=chosen))


if __name__=='__main__':
    try:run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
