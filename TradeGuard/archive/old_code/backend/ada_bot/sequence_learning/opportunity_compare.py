"""Fixed tabular baselines for the existing opportunity target; offline only."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[_key]='6'
import copy
import hashlib
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from . import opportunity as prior
from . import regularized as reg
from .data import ROOT, fit_scaler, transform
from .diagnostics import groups
from .runner import stamp
from ..night_search import read, write

HOME=prior.HOME.parent/'opportunity_compare_v1'
SETTINGS=dict(seed=101002,threads=6,
    logistic=dict(C=.1,solver='lbfgs',max_iter=1500,tol=.0001),
    boosting=dict(learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=100,
                  l2_regularization=10.,max_bins=255,early_stopping=False,warm_start=True),
    boosting_checkpoints=[50,100,150,200],
    selection='per-horizon minimum internal-validation raw Brier; no final-period selection',
    interpretation=dict(samples=2048,shift_bars=[288,2016],period='internal validation only'),
    calibration='same positive-slope sigmoid and disjoint calibration block as prior experiment',
    deployment=False)


def cached_inputs():
    """Reuse exact cached labels and source features; fail on any provenance mismatch."""
    old=read(prior.HOME/'plan.json')
    folder=Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
    names=read(folder/'features.json')['features']
    if names!=old['features'] or any(not n.startswith('f_') for n in names):
        raise ValueError('FEATURE_CONTRACT')
    with np.load(folder/'prepared.npz') as a:
        times=a['times'].copy();raw=a['x'].astype(np.float32)
    with np.load(prior.HOME/'labels.npz') as a:
        if not np.array_equal(times,a['times']):raise ValueError('LABEL_ALIGNMENT')
        status=a['status'].copy()
    if not np.isin(status,[-1,0,1,2,3]).all():raise ValueError('UNKNOWN_LABEL')
    y=np.zeros((len(times),3,3),dtype=np.float32)
    y[:,:,0]=np.where(status==1,1,-1);y[status==-1]=np.nan
    digest=hashlib.sha256()
    for value in (times,raw,y,status):digest.update(value.tobytes())
    if digest.hexdigest()!=old['source_hash']:raise ValueError('SOURCE_CHANGED')
    indices=reg.splits(times,y)
    ranges={k:[stamp(times[v[0]]),stamp(times[v[-1]])] for k,v in indices.items()}
    if ranges!=old['ranges'] or {k:len(v) for k,v in indices.items()}!=old['sizes']:
        raise ValueError('SPLIT_CHANGED')
    return times,raw,y,names,indices,old


def booster_fit(train_x,train_y,val_x,val_y,config,checkpoints,seed,notify=lambda s:None):
    """Only fitting and internal-validation data can enter selection."""
    model=HistGradientBoostingClassifier(**config,random_state=seed)
    rows=[];best=None;best_score=float('inf');best_iteration=None
    for iterations in checkpoints:
        notify(dict(iterations=iterations))
        model.set_params(max_iter=iterations);model.fit(train_x,train_y)
        p=model.predict_proba(val_x)[:,1];score=float(np.mean((p-val_y)**2))
        rows.append(dict(iterations=iterations,validation_brier=score))
        if score<best_score:
            best_score=score;best_iteration=iterations;best=copy.deepcopy(model)
    return best,dict(validation_brier=best_score,selected_iterations=best_iteration,curve=rows)


def save_model(path,model):
    temp=path.with_suffix('.tmp');joblib.dump(model,temp);temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_winners(selections,neural_validation):
    return [min({'logistic':selections['logistic'][j]['validation_brier'],
                 'boosting':selections['boosting'][j]['validation_brier'],
                 'TCN':neural_validation[j]},
                key=lambda k:{'logistic':selections['logistic'][j]['validation_brier'],
                              'boosting':selections['boosting'][j]['validation_brier'],
                              'TCN':neural_validation[j]}[k]) for j in range(3)]


def group_sensitivity(model,x,truth,names,samples=2048,lags=(288,2016)):
    """Disrupt groups only within internal validation; descriptive, not causal importance."""
    pick=np.linspace(0,len(x)-1,min(samples,len(x)),dtype=int)
    target=truth[pick];base=model.predict_proba(x[pick])[:,1]
    base_brier=float(np.mean((base-target)**2))
    auc=lambda p:float(roc_auc_score(target,p)) if len(np.unique(target))==2 else None
    base_auc=auc(base);out=[]
    for name,cols in groups(names).items():
        if not cols:continue
        shifts=[]
        for lag in lags:
            changed=x[pick].copy();donor=(pick-lag)%len(x)
            changed[:,cols]=x[np.ix_(donor,cols)]
            prob=model.predict_proba(changed)[:,1];a=auc(prob)
            shifts.append(dict(lag_bars=lag,brier_increase=float(np.mean((prob-target)**2))-base_brier,
                               auc_drop=base_auc-a if a is not None else None))
        out.append(dict(group=name,features=len(cols),shifts=shifts,
                        mean_brier_increase=float(np.mean([s['brier_increase'] for s in shifts]))))
    return dict(rows=len(pick),base_brier=base_brier,base_auc=base_auc,groups=out)


def evaluate(y,p,base,times):
    return dict(metrics=prior.metrics(y,p,base),versus_constant=reg.paired_ci(times,y[:,:,0]>0,p,base))


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'summary.json').exists():return
    started=time.monotonic()
    def notify(s):write(HOME/'status.json',dict(**s,updated_at=time.time(),elapsed_seconds=time.monotonic()-started))
    notify(dict(stage='PREPARING'))
    times,raw,y,names,idx,old=cached_inputs()
    source_files=[Path(__file__),Path(prior.__file__),Path(reg.__file__),Path(__file__).with_name('data.py')]
    preserved_files=['plan.json','frozen_selection.json','calibrator.json','confirmation.npz','final.npz','summary.json']
    preserved={n:hashlib.sha256((prior.HOME/n).read_bytes()).hexdigest() for n in preserved_files}
    plan=dict(settings=SETTINGS,source_hash=old['source_hash'],label_contract=old['contract'],
              ranges=old['ranges'],sizes=old['sizes'],features=names,sklearn_version=sklearn.__version__,
              code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
              input_artifact_hashes=preserved,
              caveat='Already researched year: retrospective model comparison, not a pristine holdout.',
              representation='Tabular: 243 features at current close; TCN: 48 historical vectors. Existing rolling features in both.')
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('FROZEN_PLAN_CHANGED')
    write(HOME/'plan.json',plan)
    med,scale=fit_scaler(raw,idx['fit']);linear=transform(raw,med,scale)
    raw=raw.copy();raw[~np.isfinite(raw)]=np.nan
    np.savez(HOME/'scaler.npz',median=med,scale=scale)
    arrays={'logistic':linear,'boosting':raw};models={};selections={}
    for family in ('logistic','boosting'):
        folder=HOME/family;folder.mkdir(exist_ok=True);models[family]=[];selections[family]=[]
        x=arrays[family]
        for j,h in enumerate(prior.CONTRACT['horizons_minutes']):
            path=folder/f'model_{h}.joblib';selection_path=folder/f'selection_{h}.json'
            notify(dict(stage='TRAINING',family=family,horizon=h))
            if path.exists() and selection_path.exists():
                record=read(selection_path)
                if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('MODEL_CHANGED')
                model=joblib.load(path)
            else:
                tx=x[idx['fit']];ty=y[idx['fit'],j,0]>0;vx=x[idx['validation']];vy=y[idx['validation'],j,0]>0
                if family=='boosting':
                    model,record=booster_fit(tx,ty,vx,vy,SETTINGS['boosting'],SETTINGS['boosting_checkpoints'],SETTINGS['seed'],
                        lambda s:notify(dict(stage='TRAINING',family=family,horizon=h,**s)))
                else:
                    model=LogisticRegression(**SETTINGS['logistic'],random_state=SETTINGS['seed'])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always');model.fit(tx,ty)
                    p=model.predict_proba(vx)[:,1]
                    record=dict(validation_brier=float(np.mean((p-vy)**2)),iterations=model.n_iter_.tolist(),
                                warnings=[str(w.message) for w in caught])
                record['sha256']=save_model(path,model);write(selection_path,record)
            models[family].append(model);selections[family].append(record)
    neural=read(prior.HOME/'frozen_selection.json')
    curves=read(prior.HOME/'model/curves.json')
    neural_validation=[m['brier'] for m in curves[neural['best_epoch']-1]['validation']]
    frozen=dict(selected_by_horizon=frozen_winners(selections,neural_validation),selections=selections,
                TCN_validation_brier=neural_validation,rule=SETTINGS['selection'])
    write(HOME/'frozen_selection.json',frozen)
    importance_path=HOME/'group_sensitivity.json'
    if importance_path.exists():importance=read(importance_path)
    else:
        notify(dict(stage='GROUP_DIAGNOSTICS',period='internal validation'))
        importance={str(h):group_sensitivity(models['boosting'][j],raw[idx['validation']],
                    y[idx['validation'],j,0]>0,names,SETTINGS['interpretation']['samples'],SETTINGS['interpretation']['shift_bars'])
                    for j,h in enumerate(prior.CONTRACT['horizons_minutes'])}
        write(importance_path,importance)
    base=(y[idx['calibration'],:,0]>0).mean(0)
    results={};calibrators={}
    # Fit every calibrator before either late-period evaluation.
    for family,ms in models.items():
        notify(dict(stage='CALIBRATING',family=family));x=arrays[family]
        cp=np.column_stack([m.predict_proba(x[idx['calibration']])[:,1] for m in ms])
        calibrators[family]=reg.calibrate_fit(cp,y[idx['calibration']])
    write(HOME/'frozen_calibrators.json',calibrators)
    for family,ms in models.items():
        results[family]={};x=arrays[family]
        for period in ('confirmation','final'):
            notify(dict(stage='EVALUATING',family=family,period=period));ii=idx[period]
            path=HOME/family/(period+'.npz')
            if path.exists():
                with np.load(path) as a:
                    if not np.array_equal(times[ii],a['times']):raise ValueError('PREDICTION_ALIGNMENT')
                    if a['model_hashes'].tolist()!=[s['sha256'] for s in selections[family]]:raise ValueError('PREDICTION_MODEL_CHANGED')
                    if not np.array_equal(a['calibrator'],np.asarray(calibrators[family])):raise ValueError('CALIBRATOR_CHANGED')
                    p=a['raw_probability'];q=a['calibrated_probability']
            else:
                p=np.column_stack([m.predict_proba(x[ii])[:,1] for m in ms]);q=reg.calibrate(p,calibrators[family])
                temp=path.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],raw_probability=p,calibrated_probability=q,
                    model_hashes=np.array([s['sha256'] for s in selections[family]]),calibrator=np.asarray(calibrators[family]))
                temp.replace(path)
            results[family][period]=dict(raw=evaluate(y[ii],p,base,times[ii]),calibrated=evaluate(y[ii],q,base,times[ii]))
    results['TCN']={}
    for period in ('confirmation','final'):
        ii=idx[period]
        with np.load(prior.HOME/(period+'.npz')) as a:
            if not np.array_equal(times[ii],a['times']):raise ValueError('TCN_ALIGNMENT')
            results['TCN'][period]=dict(raw=evaluate(y[ii],a['raw_probability'],base,times[ii]),
                calibrated=evaluate(y[ii],a['calibrated_probability'],base,times[ii]))
    assert preserved=={n:hashlib.sha256((prior.HOME/n).read_bytes()).hexdigest() for n in preserved_files}
    summary=dict(plan=plan,frozen_selection=frozen,results=results,group_sensitivity=importance,
                 runtime_seconds=time.monotonic()-started,prior_artifacts_unchanged=True,
                 limitations=[plan['caveat'],plan['representation'],
                    'LONG only; one asset, one seed, fixed label thresholds and assumed costs.',
                    'Group shifts can create out-of-distribution combinations; not causal or unique importance.',
                    'Overlapping labels; daily bootstrap is approximate. Top tails are not independent trades.',
                    'Calibration may deteriorate under changing prevalence; no correction from final data.',
                    'No trading thresholds, strategy simulation or online deployment.'])
    report(summary)
    write(HOME/'summary.json',summary);notify(dict(stage='COMPLETE'))


def report(summary):
    lines=['# Сравнение обучаемых моделей LONG-возможностей','',
        'Одна цель: +2 ATR плюс 0,14% раньше −1 ATR. Все модели проверены на одинаковых строках.',
        'Параметры и периоды зафиксированы до обучения. Последний отрезок уже изучался ранее в проекте.',
        'Линейная модель и бустинг обучают коэффициенты/деревья по примерам; готовые торговые правила не перебираются.',
        '', '| Модель | Горизонт | AUC | PR AUC | Brier | GOOD в целом | GOOD top 10% | Lift |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for family in ('TCN','logistic','boosting'):
        for r in summary['results'][family]['final']['calibrated']['metrics']:
            t=r['top'][0]
            lines.append(f"| {family} | {r['horizon_minutes']} мин | {r['auc']:.4f} | {r['pr_auc']:.4f} | {r['brier']:.4f} | {r['good_rate']:.2%} | {t['good_rate']:.2%} | {t['lift']:.3f} |")
    lines+=['','## Выбор до финальной оценки','',str(summary['frozen_selection']['selected_by_horizon']),
            'Порядок: 30, 120, 360 минут. Этот выбор не меняется после оценки последнего периода.',
            '', '## Чувствительность бустинга к группам признаков','',
            'На внутренней проверке сдвигается одна группа. Положительная разница Brier: нарушение группы ухудшило прогноз. Это не доказательство причинности.',
            '| Горизонт | Группа | Изменение Brier |','|---|---|---:|']
    for h,r in summary['group_sensitivity'].items():
        for g in sorted(r['groups'],key=lambda v:-v['mean_brier_increase']):
            lines.append(f"| {h} | {g['group']} | {g['mean_brier_increase']:+.6f} |")
    lines+=['','Сырые/калиброванные метрики, фиксированные корзины и top 10/5/2/1% находятся в summary.json.',
            *summary['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    try:
        with threadpool_limits(limits=6):run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
