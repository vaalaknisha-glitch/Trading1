"""Counterfactual exit action values; chronological historical PAPER research only.

Each target is a committed continuation, not optimal RL and not a guaranteed return.
Future OHLC is used only for labels. No live order flow is fabricated historically.
"""
import os
from .runtime import TRAIN_THREADS
os.environ.setdefault('OMP_NUM_THREADS',str(TRAIN_THREADS))
import copy
import hashlib
import json
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .config import HOME,Settings
from .store import dump,Store
from .experience import new_episode,vector,close_r,STATE_NAMES
from .dynamic_exit import ACTIONS,apply_action,trail,target_hit
from .action_learning import fit_head

DIRECTORY=HOME/'dynamic_exit'
MODEL=DIRECTORY/'policy.joblib'
REPORT=DIRECTORY/'status.json'
UPDATE_REPORT=DIRECTORY/'retraining.json'

def update_report(value):
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    temp=UPDATE_REPORT.with_suffix('.tmp');temp.write_text(dump(value),encoding='utf8');temp.replace(UPDATE_REPORT)

def ready_for_update(data,after):
    if data is None:return False
    fresh=data['opened']>after
    return int(fresh.sum())>=400 and len(np.unique(data['opened'][fresh]))>=40

def update():
    """Fresh chronological audit per attempt; no new model is installed on rejection."""
    from .exit_experience import arrays
    started=time.time();store=Store()
    try:
        if not MODEL.exists():return
        old=joblib.load(MODEL);c=Settings(**store.get('settings',{}))
        data,meta=prepare(c)
        if old['names']!=meta['names']:raise ValueError('Exit feature schema mismatch')
        after=max(float(data['end'].max()),float(store.get('exit_audit_watermark',0)),float(old['meta'].get('observed_until',0)))
        live=arrays(store,meta['names'],meta['contract'])
        if not ready_for_update(live,after):
            update_report(dict(state='COLLECTING',created=time.time(),automatic=True,
                fresh_states=int((live['opened']>after).sum()) if live is not None else 0,
                required_states=400,required_time_groups=40));return
        fresh=live['opened']>after;groups=np.unique(live['opened'][fresh]);cut=float(groups[int(len(groups)*.7)])
        merged={k:np.concatenate([data[k],live[k]]) for k in data}
        # Audit consists only of newly observed episodes after the incumbent/audit watermark.
        audit=merged['opened']>=cut
        if audit.sum()<100 or (merged['end']<cut).sum()<200:
            update_report(dict(state='COLLECTING',automatic=True,reason='Insufficient purged train/audit rows'));return
        update_report(dict(state='TRAINING',automatic=True,started=started,cut=cut,fresh_states=int(fresh.sum())))
        models={};metrics={}
        for j,a in enumerate(ACTIONS[:-1]):
            models[a],metrics[a]=fit_head(merged['x'],merged['y'][:,j],merged['opened'],merged['end'],cut,old['models'][a])
        with threadpool_limits(limits=TRAIN_THREADS):
            def value(heads):
                pred=np.column_stack([heads[a].predict(merged['x'][audit]) for a in ACTIONS[:-1]]+[np.zeros(audit.sum())])
                outcome=np.column_stack([merged['y'][audit],np.zeros(audit.sum())])
                return float(outcome[np.arange(len(outcome)),pred.argmax(axis=1)].mean())
            candidate=value(models);incumbent=value(old['models'])
        baseline=float(merged['y'][audit,0].mean())
        passed=all(m['passed'] for m in metrics.values()) and candidate>max(0.,baseline,incumbent)
        observed_until=float(live['end'].max())
        result=dict(state='PROMOTED' if passed else 'CANDIDATE_REJECTED',automatic=True,created=time.time(),
            runtime_seconds=time.time()-started,heads=metrics,cut=cut,previous_watermark=after,
            observed_until=observed_until,audit_rows=int(audit.sum()),live_states=len(live['x']),
            candidate_advantage_r=candidate,incumbent_advantage_r=incumbent,baseline_advantage_r=baseline,
            limitation='Observed counterfactuals with modeled costs; not independent portfolio performance')
        # Save candidate separately even when it fails; the incumbent file stays intact.
        candidate_bundle=dict(models=models,names=meta['names'],meta={**old['meta'],**result,'active':passed})
        temp=DIRECTORY/'candidate.tmp';joblib.dump(candidate_bundle,temp);temp.replace(DIRECTORY/'candidate.joblib')
        if passed:
            temp=MODEL.with_suffix('.tmp');joblib.dump(candidate_bundle,temp);temp.replace(MODEL)
            report({**candidate_bundle['meta'],'state':'READY'})
        store.set('exit_audit_watermark',observed_until)
        update_report(result)
    finally:store.db.close()

def report(value):
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    temp=REPORT.with_suffix('.tmp');temp.write_text(dump(value),encoding='utf8');temp.replace(REPORT)

def state_vector(features,names,p,price,now,atr):
    target=p.get('target')
    return vector(features,names,p,price,now,atr)+[
        None if target is None else p['d']*(target-price)/p['risk'],
        float(target is None),p.get('dynamic_trail_atr',0.)]

def minute_step(p,row,atr):
    """Old barriers first; conservative ambiguous/gap execution; trail at close."""
    opened,op,high,low,price=row[:5];d=p['d'];stop=p['stop'];now=opened+60
    hit_stop=low<=stop if d==1 else high>=stop
    hit_target=p.get('target') is not None and (high>=p['target'] if d==1 else low<=p['target'])
    if hit_stop:
        fill=min(op,stop) if d==1 else max(op,stop)
        return close_r(p,fill),'STOP_AMBIGUOUS' if hit_target else 'STOP'
    if hit_target:return close_r(p,p['target']),'TARGET'
    if now-p['opened']>=p['config']['max_hold_hours']*3600:return close_r(p,price),'TIME'
    trail(p,price,atr)
    if p.get('dynamic_trail_atr') is None and d*(price-p['entry'])>=p['risk']:
        candidate=p['best']-d*p['config']['trail_atr']*atr
        p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
    return None

def branch(p,action,price,atr,path,atrs):
    if action=='CLOSE':return close_r(p,price)
    p=copy.deepcopy(p);apply_action(p,action,price,atr)
    for row,a in zip(path,atrs):
        result=minute_step(p,row,a)
        if result:return result[0]
    raise ValueError('Incomplete exit outcome; never zero-fill or force incomplete labels')

def prepare(c):
    """Frozen local snapshots, both sides, fixed sampling; every future horizon complete."""
    from backend.ada_bot.evolution.features import build
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    cache=DIRECTORY/'history.npz';manifest=DIRECTORY/'history.json'
    contract={k:c.model_dump()[k] for k in ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')}
    if cache.exists():
        meta=json.loads(manifest.read_text(encoding='utf8'))
        if meta['contract']!=contract:raise ValueError('Exit contract mismatch')
        return dict(np.load(cache)),meta
    xs=[];ys=[];opened=[];ends=[];sources=[];names=None
    for file in sorted((HOME/'candles').glob('*.npy')):
        m=np.load(file);aligned=np.flatnonzero(m[:,0]%3600==0)
        if not len(aligned):continue
        m=m[aligned[0]:]
        if len(m)<5*1440 or np.any(np.diff(m[:,0])!=60):continue
        # Live candle caches roll forward; persist the exact causal source before use.
        frozen=DIRECTORY/'sources';frozen.mkdir(exist_ok=True)
        np.save(frozen/file.name,m)
        times,x,current_names,prices=build(m)
        if names is not None and names!=current_names:raise ValueError('Schema mismatch')
        names=current_names
        # At each minute OPEN only features whose 5m candle has already CLOSED.
        known=np.searchsorted(times,m[:,0],side='right')-1
        atrcol=names.index('f_5m_atr_fraction')
        atrs=np.full(len(m),np.nan)
        valid=known>=0
        # The feature's own closed price, not a future minute's close.
        feature_close=m[np.maximum(0,np.searchsorted(m[:,0],times)-1),4]
        atrs[valid]=x[known[valid],atrcol]*feature_close[known[valid]]
        starts=np.flatnonzero((times%7200==0)&(times>=m[0,0]+3*86400)&(times+c.max_hold_hours*3600<=m[-1,0]+60))
        before=len(xs)
        for i in starts:
            begin=int(np.searchsorted(m[:,0],times[i]));end=begin+int(c.max_hold_hours*60)
            if not np.all(np.isfinite(atrs[begin:end])) or np.any(atrs[begin:end]<=0):continue
            for side in ('LONG','SHORT'):
                # Include states from several fixed continuations, not only baseline survivors.
                for trajectory in ('KEEP','PROTECT','EXTEND','RIDE'):
                    f=dict(zip(names,x[i].tolist()));p=new_episode(file.stem,side,m[begin,1],m[begin,1],atrs[begin],times[i],c,f)
                    for j in range(begin,end):
                        now=m[j,0];price=m[j,1];a=atrs[j]
                        # A gap through a barrier cannot be rescued by changing it.
                        if p['d']*(price-p['stop'])<=0 or target_hit(p,price):break
                        if now%1800==0 and now-p['opened']>=300:
                            f=dict(zip(names,x[known[j]].tolist()))
                            v=state_vector(f,names,p,price,now,a)
                            immediate=close_r(p,price)
                            y=[branch(p,action,price,a,m[j:end],atrs[j:end])-immediate for action in ACTIONS[:-1]]
                            xs.append(v);ys.append(y);opened.append(p['opened']);ends.append(m[end-1,0]+60)
                        if j==begin:apply_action(p,trajectory,price,a)
                        if minute_step(p,m[j],a):break
        sources.append(dict(symbol=file.stem,start=float(m[0,0]),end=float(m[-1,0]+60),states=len(xs)-before,sha256=hashlib.sha256(m.tobytes()).hexdigest()))
        report(dict(state='PREPARING',sources=sources,rows=len(xs)))
    if not xs:raise ValueError('No complete exit states')
    data=dict(x=np.asarray(xs,dtype=np.float32),y=np.asarray(ys),opened=np.asarray(opened),end=np.asarray(ends))
    meta=dict(names=names,contract=contract,sources=sources,actions=ACTIONS,
        features=names+STATE_NAMES+['target_distance_r','target_disabled','trailing_atr_multiple'],
        fidelity='1m OHLC; unknown spread; fees/slippage; stop first; no funding; future used only for outcomes')
    temp=cache.with_suffix('.tmp')
    with temp.open('wb') as h:np.savez_compressed(h,**data)
    temp.replace(cache);manifest.write_text(dump(meta),encoding='utf8')
    return data,meta

def run():
    started=time.time();store=Store();c=Settings(**store.get('settings',{}));store.db.close()
    data,meta=prepare(c);unique=np.unique(data['opened']);cut=float(unique[int(len(unique)*.7)])
    models={};metrics={}
    report(dict(state='TRAINING',rows=len(data['x']),cut=cut))
    for j,action in enumerate(ACTIONS[:-1]):
        models[action],metrics[action]=fit_head(data['x'],data['y'][:,j],data['opened'],data['end'],cut)
    audit=data['opened']>=cut
    with threadpool_limits(limits=TRAIN_THREADS):
        predictions=np.column_stack([models[a].predict(data['x'][audit]) for a in ACTIONS[:-1]]+[np.zeros(audit.sum())])
    selected=predictions.argmax(axis=1)
    outcomes=np.column_stack([data['y'][audit],np.zeros(audit.sum())])
    actual=outcomes[np.arange(len(outcomes)),selected]
    # Predefined activation check, never tune thresholds after looking at audit.
    passed=all(m['passed'] for m in metrics.values()) and float(actual.mean())>max(0.,float(outcomes[:,0].mean()))
    status=dict(state='READY',active=passed,created=time.time(),runtime_seconds=time.time()-started,rows=len(data['x']),
        audit_rows=int(audit.sum()),cut=cut,heads=metrics,actions=ACTIONS,contract=meta['contract'],
        chosen_mean_advantage_r=float(actual.mean()),baseline_mean_advantage_r=float(outcomes[:,0].mean()),
        selected_counts={a:int((selected==j).sum()) for j,a in enumerate(ACTIONS)},
        interpretation='Counterfactual state audit, NOT portfolio PnL or independent trades; no proof of profitability',
        fidelity=meta['fidelity'],sources=meta['sources'])
    bundle=dict(models=models,names=meta['names'],meta=status)
    temp=MODEL.with_suffix('.tmp');joblib.dump(bundle,temp);temp.replace(MODEL);report(status)

class ExitPolicy:
    def __init__(self):self.bundle=None;self.stamp=0
    def load(self):
        if MODEL.exists() and MODEL.stat().st_mtime!=self.stamp:
            self.bundle=joblib.load(MODEL);self.stamp=MODEL.stat().st_mtime
    def decide(self,features,p,price,now,atr,*,research=False):
        if not self.bundle or (not research and not self.bundle['meta']['active']) or p.get('quality')!='OBSERVED_QUOTES':return None
        v=np.asarray([state_vector(features,self.bundle['names'],p,price,now,atr)],dtype=float)
        with threadpool_limits(limits=2):values={a:float(m.predict(v)[0]) for a,m in self.bundle['models'].items()}
        if not all(np.isfinite(v) for v in values.values()):return None
        values['CLOSE']=0.;action=max(values,key=values.get)
        return dict(action=action,values_r=values,model_created=self.bundle['meta']['created'])
    def status(self):return json.loads(REPORT.read_text(encoding='utf8')) if REPORT.exists() else dict(state='NOT_STARTED',active=False)

if __name__=='__main__':
    import msvcrt
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    lock=(DIRECTORY/'run.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit(0)
    import sys
    updating='--update' in sys.argv
    try:update() if updating else run()
    except Exception as exc:
        (update_report if updating else report)(dict(state='ERROR',active=False,error=f'{type(exc).__name__}: {exc}'));raise
