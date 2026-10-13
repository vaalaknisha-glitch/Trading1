"""Independent pooled model. Chronological train/calibrate/audit, never a strategy search."""
import os
from .runtime import TRAIN_THREADS
os.environ.setdefault('OMP_NUM_THREADS',str(TRAIN_THREADS))
os.environ.setdefault('OPENBLAS_NUM_THREADS',str(TRAIN_THREADS))
import json
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score
from threadpoolctl import threadpool_limits
from .config import HOME
from .store import dump

ROOT=Path(__file__).resolve().parents[2]
MODEL=HOME/'model.joblib'

def labels(minutes,times,prices,atrs):
    """Closed signal price; only subsequent complete minutes may supply outcomes."""
    result=np.full(len(times),-1,dtype=np.int8)
    starts=np.searchsorted(minutes[:,0],times)
    for j,(i,t,p,a) in enumerate(zip(starts,times,prices,atrs)):
        if not np.isfinite(a) or a<=0:continue
        b=minutes[i:i+30]
        if len(b)!=30 or not np.array_equal(b[:,0],t+np.arange(30)*60):continue
        u=np.flatnonzero(b[:,2]>=p+a);d=np.flatnonzero(b[:,3]<=p-a)
        up=int(u[0]) if len(u) else 30;down=int(d[0]) if len(d) else 30
        result[j]=1 if up<down else 0 if down<up else 2 if up==30 else -1
    return result

def split(times,boundaries=None):
    unique=np.unique(times)
    a,b=boundaries or (unique[int(len(unique)*.6)],unique[int(len(unique)*.8)])
    return times<a-1800,(times>=a)&(times<b-1800),times>=b

def probabilities(bundle,x):
    with threadpool_limits(limits=TRAIN_THREADS):
        raw=bundle['model'].predict_proba(np.asarray(x,dtype=float))
        return bundle['calibrator'].predict_proba(np.log(np.clip(raw,1e-7,1)))

def train(x,y,times,names,origin,boundaries=None):
    if any(n.startswith('o_') for n in names):raise ValueError('Future features forbidden')
    train_mask,cal,audit=split(times,boundaries)
    for m in (train_mask,cal,audit):
        if m.sum()<100 or len(np.unique(y[m]))!=3:raise ValueError('Insufficient chronological class coverage')
    # Fixed configuration before audit. No validation-driven tuning/promotion claim.
    with threadpool_limits(limits=TRAIN_THREADS):
        model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.06,
            l2_regularization=10,min_samples_leaf=100,early_stopping=False,random_state=42017)
        model.fit(x[train_mask],y[train_mask])
        calibrator=LogisticRegression(C=1,max_iter=300,random_state=42017)
        calibrator.fit(np.log(np.clip(model.predict_proba(x[cal]),1e-7,1)),y[cal])
        bundle=dict(model=model,calibrator=calibrator,names=names)
        p=probabilities(bundle,x[audit]);baseline=np.bincount(y[train_mask],minlength=3)/train_mask.sum()
        metrics=dict(log_loss=float(log_loss(y[audit],p,labels=[0,1,2])),
            baseline_log_loss=float(log_loss(y[audit],np.tile(baseline,(audit.sum(),1)),labels=[0,1,2])),
            accuracy=float(accuracy_score(y[audit],p.argmax(1))),rows=int(audit.sum()),
            classes={'0':'DOWN first −1 ATR','1':'UP first +1 ATR','2':'neither within 30m'},
            by_probability={})
        for side,index in [('LONG',1),('SHORT',0)]:
            metrics['by_probability'][side]={}
            for threshold in (.4,.5,.6,.7):
                m=p[:,index]>=threshold;n=int(m.sum())
                metrics['by_probability'][side][str(threshold)]=dict(count=n,actual=float((y[audit][m]==index).mean()) if n else None)
    meta=dict(created=time.time(),origin=origin,feature_count=len(names),train_rows=int(train_mask.sum()),calibration_rows=int(cal.sum()),
        train_range=[float(times[train_mask].min()),float(times[train_mask].max())],
        calibration_range=[float(times[cal].min()),float(times[cal].max())],audit_range=[float(times[audit].min()),float(times[audit].max())],
        audit=metrics,config=model.get_params(),scope='PAPER research; audit is not trading profit',
        missing='NaN retained by HGB; no unavailable OI/orderbook/news synthesized')
    bundle['meta']=meta
    return bundle

def bootstrap():
    HOME.mkdir(parents=True,exist_ok=True)
    if MODEL.exists():return joblib.load(MODEL)
    started=time.time();parts=[];names=None
    sources=[('ADAUSDT',ROOT/'data/ada_bot/evolution/1790796277661988100'),
             ('HBARUSDT',ROOT/'data/ada_bot/cross_market/HBARUSDT/experiment')]
    for symbol,folder in sources:
        d=np.load(folder/'prepared.npz');schema=json.loads((folder/'features.json').read_text(encoding='utf8'))['features']
        if names is not None and schema!=names:raise ValueError('Feature schema mismatch')
        names=schema;t=d['times'];x=d['x'];prices=d['closes']
        y=labels(d['minutes'],t,prices,x[:,names.index('f_5m_atr_fraction')]*prices)
        keep=(y>=0)&(np.arange(len(y))%2==0)
        parts.append((x[keep],y[keep],t[keep]))
        (HOME/'training.json').write_text(dump(dict(state='TRAINING',stage='prepared '+symbol,started=started)),encoding='utf8')
    x=np.concatenate([p[0] for p in parts]);y=np.concatenate([p[1] for p in parts]);t=np.concatenate([p[2] for p in parts])
    bundle=train(x,y,t,names,[s[0] for s in sources]);bundle['meta']['runtime_seconds']=time.time()-started
    temporary=MODEL.with_suffix('.tmp');joblib.dump(bundle,temporary);temporary.replace(MODEL)
    (HOME/'training.json').write_text(dump(dict(state='READY',**bundle['meta'])),encoding='utf8')
    return bundle

def update():
    """Chronological refit with newly matured live samples; isolated from other bots."""
    from .store import Store
    store=Store();rows=store.db.execute('SELECT symbol,t,features,outcome FROM samples WHERE outcome IN (0,1,2) ORDER BY t,symbol').fetchall()
    previous=store.get('last_training_rows',0)
    if len(rows)-previous<1000:return
    incumbent=joblib.load(MODEL);names=incumbent['names'];parts=[]
    for folder in (ROOT/'data/ada_bot/evolution/1790796277661988100',ROOT/'data/ada_bot/cross_market/HBARUSDT/experiment'):
        d=np.load(folder/'prepared.npz');y=labels(d['minutes'],d['times'],d['closes'],d['x'][:,names.index('f_5m_atr_fraction')]*d['closes'])
        keep=(y>=0)&(np.arange(len(y))%2==0);parts.append((d['x'][keep],y[keep],d['times'][keep]))
    live_x=np.array([[json.loads(r[2]).get(n,np.nan) for n in names] for r in rows],dtype=float)
    parts.append((live_x,np.array([r[3] for r in rows]),np.array([r[1] for r in rows])))
    x=np.concatenate([p[0] for p in parts]);y=np.concatenate([p[1] for p in parts]);t=np.concatenate([p[2] for p in parts])
    # Fit/calibrate/audit on the recent expanding sample. Reserve the latest 20% of LIVE time for audit.
    # Training function uses an explicit time split shared across symbols.
    live_times=np.unique([r[1] for r in rows]);boundaries=(live_times[int(len(live_times)*.6)],live_times[int(len(live_times)*.8)])
    bundle=train(x,y,t,names,sorted(set(incumbent['meta']['origin'])|{r[0] for r in rows}),boundaries)
    _,_,audit=split(t,boundaries);old=probabilities(incumbent,x[audit]);old_loss=float(log_loss(y[audit],old,labels=[0,1,2]))
    promoted=bundle['meta']['audit']['log_loss']<old_loss
    report=dict(state='UPDATED' if promoted else 'CANDIDATE_REJECTED',live_rows=len(rows),created=time.time(),
        incumbent_log_loss=old_loss,candidate=bundle['meta'],note='Research-only promotion on chronological audit; future paper observation is the next independent test')
    (HOME/'retraining.json').write_text(dump(report),encoding='utf8')
    if promoted:
        temporary=MODEL.with_suffix('.tmp');joblib.dump(bundle,temporary);temporary.replace(MODEL)
        (HOME/'training.json').write_text(dump(dict(state='READY',**bundle['meta'])),encoding='utf8')
    store.set('last_training_rows',len(rows));store.db.close()

if __name__=='__main__':
    import msvcrt
    HOME.mkdir(parents=True,exist_ok=True)
    lock=(HOME/'training.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit(0)
    try:bootstrap()
    except Exception as exc:
        HOME.mkdir(parents=True,exist_ok=True)
        (HOME/'training.json').write_text(dump(dict(state='ERROR',error=str(exc))),encoding='utf8');raise
    if '--update' in __import__('sys').argv:update()
