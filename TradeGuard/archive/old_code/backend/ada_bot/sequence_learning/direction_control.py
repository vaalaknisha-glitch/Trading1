"""Frozen three-class direction experiment with training-defined activity strata."""
from . import opportunity_compare as compare
from . import opportunity_prior_year as older
from . import opportunity as opportunity
from . import regularized as reg
from .data import ROOT
from .runner import stamp
from ..night_search import read,write
import hashlib
from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits

HOME=opportunity.HOME.parent/'direction_control_v1'
CONTRACT=dict(opportunity.CONTRACT,horizons_minutes=[30],favorable_atr=1.,adverse_atr=1.,fee_each=0.,slippage_each=0.)
SETTINGS=dict(version='ADA_DIRECTION_CONTROL_V1',horizon_minutes=30,barriers_atr=[1.,1.],
    classes={'0':'DOWN_FIRST','1':'UP_FIRST','2':'NO_TOUCH'},ambiguous='excluded and counted; no invented direction',
    config=older.CONFIG,score='P(UP_FIRST) - P(DOWN_FIRST)',cutoff='max(0, calibration-period 90th percentile); strictly greater',
    calibration='none; raw multiclass probabilities, calibration block sets cutoff and constant baseline only',
    activity_features=['f_5m_atr_fraction','f_5m_rvol_12'],activity_quantiles=[1/3,2/3],
    matching='selected vs unselected resolved events in same training-defined ATR/RVOL stratum; selected weights',
    bootstrap_days=500,threads=6,training_fraction=.5,threshold_search=False,deployment=False)


def activity_edges(x,fit):
    return [np.nanquantile(x[fit,j],[1/3,2/3]).tolist() for j in range(2)]


def activity_bins(x,edges):
    bins=np.searchsorted(edges[0],x[:,0],side='right')*3+np.searchsorted(edges[1],x[:,1],side='right')
    bins[~np.isfinite(x).all(1)]=9
    return bins


def cutoff_from_past(p):
    return float(max(0.,np.quantile(p[:,1]-p[:,0],.9)))


def matched(times,labels,selected,bins,draws=500):
    """Condition on observed resolved labels only for evaluation, never for selection."""
    days=np.unique(times//86400);day_index=np.searchsorted(days,times//86400)
    counts=np.zeros((len(days),10,4))
    resolved=(labels==0)|(labels==1)
    for k,mask in enumerate((resolved&selected&(labels==1),resolved&selected,
                             resolved&~selected&(labels==1),resolved&~selected)):
        np.add.at(counts[:,:,k],(day_index[mask],bins[mask]),1)
    def effect(totals):
        valid=(totals[:,1]>0)&(totals[:,3]>0)
        t=totals[valid]
        return float(np.sum(t[:,1]*(t[:,0]/t[:,1]-t[:,2]/t[:,3]))/t[:,1].sum()) if len(t) else None
    totals=counts.sum(0);point=effect(totals);rng=np.random.default_rng(101002);est=[]
    for _ in range(draws):
        value=effect(counts[rng.integers(0,len(days),len(days))].sum(0))
        if value is not None:est.append(value)
    table=[]
    for b,t in enumerate(totals):
        table.append(dict(stratum=b,selected_resolved=int(t[1]),control_resolved=int(t[3]),
            selected_up_rate=float(t[0]/t[1]) if t[1] else None,control_up_rate=float(t[2]/t[3]) if t[3] else None))
    return dict(excess=point,interval95=np.quantile(est,[.025,.975]).tolist() if est else None,strata=table,
        selected_resolved=int(totals[:,1].sum()),covered_selected=int(totals[(totals[:,3]>0),1].sum()))


def evaluate(times,y,p,cutoff,bins,terminal,base):
    valid=np.isin(y,[0,1,2]);resolved=np.isin(y,[0,1]);selected=(p[:,1]-p[:,0])>cutoff
    conditional=p[:,1]/np.maximum(p[:,0]+p[:,1],1e-12)
    groups={}
    for name,m in [('all',valid),('selected',valid&selected)]:
        n=int(m.sum());r=m&resolved
        groups[name]=dict(count=n,up=int(np.sum(m&(y==1))),down=int(np.sum(m&(y==0))),neutral=int(np.sum(m&(y==2))),
            up_rate_resolved=float(np.mean(y[r]==1)) if r.any() else None,
            terminal_mean_pct=float(terminal[m].mean()) if n else None,
            terminal_minus_assumed_cost_pct=float(terminal[m].mean()-.14) if n else None)
    onehot=np.eye(3)[y[valid].astype(int)]
    return dict(count=len(y),ambiguous=int(np.sum(y==3)),missing=int(np.sum(y==-1)),groups=groups,
        conditional_direction_auc=float(roc_auc_score(y[resolved],conditional[resolved])) if len(np.unique(y[resolved]))==2 else None,
        multiclass_brier=float(np.mean(np.sum((p[valid]-onehot)**2,axis=1))),
        constant_brier=float(np.mean(np.sum((base-onehot)**2,axis=1))),
        log_loss=float(log_loss(y[valid],p[valid],labels=[0,1,2])),
        activity_matched=matched(times,y,selected,bins),selected_total=int(selected.sum()))


def load_year(year):
    if year==2025:
        home=older.HOME;meta=read(home/'features.json');chunks=[]
        for record in meta['archives']:
            blob=(home/'archives'/f"ADAUSDT-1m-{record['month']}.zip").read_bytes()
            if hashlib.sha256(blob).hexdigest()!=record['sha256']:raise ValueError('ARCHIVE_CHANGED')
            a=older.decode_archive(blob);chunks.append(a[(a[:,0]>=older.START-3*86400)&(a[:,0]<older.END)])
        minutes=np.concatenate(chunks)
        if hashlib.sha256(minutes.tobytes()).hexdigest()!=meta['source_hash']:raise ValueError('SOURCE_CHANGED')
        with np.load(home/'prepared.npz') as z:times,x,old_y=z['times'],z['x'],z['y']
        names=meta['features']
    else:
        times,x,old_y,names,_,_=compare.cached_inputs()
        folder=Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
        with np.load(folder/'prepared.npz') as z:minutes=z['minutes']
    ix=np.searchsorted(minutes[:,0],times)-1
    if not np.array_equal(minutes[ix,0]+60,times):raise ValueError('REFERENCE_ALIGNMENT')
    closes=minutes[ix,4];atr=x[:,names.index('f_5m_atr_fraction')]*closes
    _,status,_=opportunity.labels(minutes,times,closes,atr,CONTRACT)
    terminal=np.full(len(times),np.nan);end=ix+30;valid=end<len(minutes)
    terminal[valid]=100*(minutes[end[valid],4]/closes[valid]-1)
    digest=hashlib.sha256()
    for a in (times,x,status,terminal):digest.update(a.tobytes())
    return times,x,status[:,0],reg.splits(times,old_y),names,terminal,digest.hexdigest()


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'summary.json').exists():return
    began=time.monotonic();results={}
    sources=[Path(__file__),Path(opportunity.__file__),Path(reg.__file__),Path(compare.__file__)]
    plan=dict(settings=SETTINGS,code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        years=[2025,2026],splits='same historical 50/10/10/10/20 split; unchanged 6h maturity purge',
        caveat='Both years previously researched; retrospective diagnostic, not a pristine prospective test.')
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('PLAN_CHANGED')
    write(HOME/'plan.json',plan)
    for year in plan['years']:
        folder=HOME/str(year);folder.mkdir(exist_ok=True)
        write(HOME/'status.json',dict(stage='PREPARING',year=year,updated_at=time.time()))
        times,x,y,idx,names,terminal,source_hash=load_year(year)
        if any(not n.startswith('f_') for n in names):raise ValueError('FEATURE_LEAKAGE')
        metadata=dict(source_hash=source_hash,ranges={k:[stamp(times[v[0]]),stamp(times[v[-1]])] for k,v in idx.items()})
        if (folder/'source.json').exists() and read(folder/'source.json')!=metadata:raise ValueError('SOURCE_CHANGED')
        write(folder/'source.json',metadata)
        fit=idx['fit'][np.isin(y[idx['fit']],[0,1,2])]
        activity=x[:,[names.index(n) for n in SETTINGS['activity_features']]]
        edges=activity_edges(activity,idx['fit']);bins=activity_bins(activity,edges)
        path=folder/'model.joblib'
        write(HOME/'status.json',dict(stage='TRAINING',year=year,updated_at=time.time()))
        if path.exists():model=joblib.load(path)
        else:
            model=HistGradientBoostingClassifier(**SETTINGS['config']);model.fit(x[fit],y[fit])
            compare.save_model(path,model)
        if model.classes_.tolist()!=[0,1,2]:raise ValueError('CLASS_CONTRACT')
        cp=model.predict_proba(x[idx['calibration']]);cutoff=cutoff_from_past(cp)
        cal_y=y[idx['calibration']];cal_y=cal_y[np.isin(cal_y,[0,1,2])]
        base=np.bincount(cal_y,minlength=3)/len(cal_y)
        frozen=dict(model_hash=hashlib.sha256(path.read_bytes()).hexdigest(),cutoff=cutoff,activity_edges=edges,
                    base=base.tolist(),fit_counts={str(c):int(np.sum(y[fit]==c)) for c in range(3)})
        if (folder/'frozen.json').exists() and read(folder/'frozen.json')!=frozen:raise ValueError('FROZEN_CHANGED')
        write(folder/'frozen.json',frozen);periods={}
        for period in ('confirmation','final'):
            ii=idx[period];saved=folder/(period+'.npz')
            if saved.exists():
                with np.load(saved) as a:
                    if not np.array_equal(a['times'],times[ii]) or str(a['model_hash'])!=frozen['model_hash']:raise ValueError('PREDICTION_CHANGED')
                    p=a['probability']
            else:
                p=model.predict_proba(x[ii]);temp=saved.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],probability=p,labels=y[ii],activity=bins[ii],model_hash=frozen['model_hash'])
                temp.replace(saved)
            periods[period]=evaluate(times[ii],y[ii],p,cutoff,bins[ii],terminal[ii],base)
        results[str(year)]=dict(**metadata,frozen=frozen,periods=periods)
        write(folder/'summary.json',results[str(year)])
    summary=dict(plan=plan,years=results,runtime_seconds=time.monotonic()-began,
                 limitations=['Raw probabilities are not calibrated. Symmetric direction labels exclude fees by design.',
                    'Matching controls only coarse ATR and RVOL bins, not all market context or causal confounding.',
                    'Ambiguous same-minute touches excluded, reported; missing never converted to neutral.',
                    'Overlapping examples; day bootstrap approximate. No profit simulation or live changes.',plan['caveat']])
    report(summary);write(HOME/'summary.json',summary)
    write(HOME/'status.json',dict(stage='COMPLETE',runtime_seconds=time.monotonic()-began,updated_at=time.time()))


def report(s):
    lines=['# Направление при сопоставимой активности','',
        'Новая цель: +1 ATR раньше −1 ATR за 30 минут, либо отсутствие касаний. Неоднозначные минуты исключены и посчитаны.',
        'Порог P(рост)−P(падение) рассчитан на предыдущем участке, без подбора. Девять групп ATR/RVOL определены только на обучающей истории.',
        '', '| Год | Период | AUC направления | Выбрано | Доля вверх среди касаний: все / выбранные | Разница после сопоставления |',
        '|---|---|---:|---:|---|---:|']
    for year,r in s['years'].items():
        for period,v in r['periods'].items():
            all_=v['groups']['all'];selected=v['groups']['selected'];effect=v['activity_matched']['excess']
            values=f"{all_['up_rate_resolved']:.2%} / {selected['up_rate_resolved']:.2%}" if selected['up_rate_resolved'] is not None else '—'
            delta=f'{100*effect:+.2f} п.п.' if effect is not None else '—'
            lines.append(f"| {year} | {period} | {v['conditional_direction_auc']:.4f} | {selected['count']} | {values} | {delta} |")
    lines+=['','AUC оценивается среди завершившихся касанием примеров; модель обучается также на отсутствии касаний.',
            'Сопоставление: выбранные и невыбранные примеры одной группы ATR/RVOL, взвешенные по выбранным. Это описательная поправка, не доказательство причинности.',
            'Все интервалы, размеры групп, нейтральные/неоднозначные исходы и конечное изменение цены — summary.json.',*s['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    try:
        with threadpool_limits(limits=6):run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
