"""Supervised action values for PAPER: enter vs skip, continue baseline vs close.

Not reinforcement learning and not an optimal policy claim. Historical OHLC labels
and live observed-quote labels keep separate provenance. All rewards are net R.
"""
import os
from .runtime import TRAIN_THREADS
os.environ.setdefault('OMP_NUM_THREADS',str(TRAIN_THREADS))
os.environ.setdefault('OPENBLAS_NUM_THREADS',str(TRAIN_THREADS))
import json
import time
import hashlib
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .config import HOME,Settings
from .store import dump,Store
from .experience import STATE_NAMES,new_episode,close_r,vector,advance

DIRECTORY=HOME/'action_learning'
MODEL=DIRECTORY/'policy.joblib'
REPORT=DIRECTORY/'status.json'

def write_report(value):
    DIRECTORY.mkdir(parents=True,exist_ok=True);temp=REPORT.with_suffix('.tmp')
    temp.write_text(dump(value),encoding='utf8');temp.replace(REPORT)

def history_episode(minutes,times,x,names,index,side,c):
    t=float(times[index]);start=int(np.searchsorted(minutes[:,0],t));end=start+int(c.max_hold_hours*60)
    path=minutes[start:end]
    if len(path)!=int(c.max_hold_hours*60) or not np.array_equal(path[:,0],t+np.arange(len(path))*60):return None
    features=dict(zip(names,x[index].tolist()));atr=features['f_5m_atr_fraction']*float(minutes[start-1,4])
    if not np.isfinite(atr) or atr<=0:return None
    # Historical spread is unavailable: zero spread, explicit cost assumption, never LIVE fidelity.
    p=new_episode('HISTORY',side,path[0,1],path[0,1],atr,t,c,features)
    state_rows=[(t,vector(features,names,p,path[0,1],t,atr),close_r(p,path[0,1]))]
    entry_vector=state_rows[0][1];result=None;last_known=index;f=features;current_atr=atr
    for row in path:
        opened,op,high,low,close=row[:5];now=opened+60;d=p['d'];old_stop=p['stop']
        hit_stop=low<=old_stop if d==1 else high>=old_stop
        hit_target=high>=p['target'] if d==1 else low<=p['target']
        if hit_stop:
            fill=min(op,old_stop) if d==1 else max(op,old_stop)
            result=dict(reward=close_r(p,fill),closed=now,reason='STOP_AMBIGUOUS' if hit_target else 'STOP');break
        if hit_target:result=dict(reward=close_r(p,p['target']),closed=now,reason='TARGET');break
        known=int(np.searchsorted(times,now,side='right')-1)
        if known!=last_known:
            f=dict(zip(names,x[known].tolist()));last_known=known
            current_atr=f['f_5m_atr_fraction']*close
            if not np.isfinite(current_atr) or current_atr<=0:current_atr=atr
        p['last_quote']=now # minute OHLC sampling has explicit separate fidelity
        result=advance(p,close,now,current_atr)
        if result:break
        if now%900==0:
            state_rows.append((now,vector(f,names,p,close,now,current_atr),close_r(p,close)))
    if result is None:return None
    return dict(opened=t,closed=result['closed'],entry=entry_vector,reward=result['reward'],states=state_rows,reason=result['reason'])

def prepare_history(c):
    """Reuse frozen local source snapshots once; never backfill missing order flow."""
    cached=DIRECTORY/'history.npz';manifest=DIRECTORY/'history.json'
    contract={k:c.model_dump()[k] for k in ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')}
    if cached.exists():
        meta=json.loads(manifest.read_text(encoding='utf8'))
        if meta['contract']!=contract:raise ValueError('Action outcome contract changed; explicit new dataset required')
        return dict(np.load(cached)),meta
    from backend.ada_bot.evolution.features import build
    entries=[];holds=[];sources=[];names=None
    for file in sorted((HOME/'candles').glob('*.npy')):
        minutes=np.load(file);starts=np.flatnonzero(minutes[:,0]%3600==0)
        if not len(starts):continue
        minutes=minutes[starts[0]:]
        if len(minutes)<5*1440 or np.any(np.diff(minutes[:,0])!=60):continue
        times,x,current_names,prices=build(minutes)
        if names is not None and names!=current_names:raise ValueError('Feature schema changed')
        names=current_names;count=0
        indices=np.flatnonzero((times%1800==0)&(times>=minutes[0,0]+3*86400)&(times+c.max_hold_hours*3600<=minutes[-1,0]+60))
        for index in indices:
            for side in ('LONG','SHORT'):
                result=history_episode(minutes,times,x,names,index,side,c)
                if result is None:continue
                count+=1;episode=len(entries)
                entries.append((result['entry'],result['reward'],result['opened'],result['closed']))
                for t,v,r in result['states']:holds.append((v,result['reward']-r,result['opened'],result['closed'],t,episode))
        sources.append(dict(symbol=file.stem,start=float(minutes[0,0]),end=float(minutes[-1,0]+60),episodes=count,sha256=hashlib.sha256(minutes.tobytes()).hexdigest()))
        write_report(dict(state='PREPARING_HISTORY',symbol=file.stem,sources=sources,entry_rows=len(entries),hold_rows=len(holds)))
    if not entries:raise ValueError('No eligible historical episodes')
    arrays=dict(entry_x=np.array([r[0] for r in entries],dtype=np.float32),entry_y=np.array([r[1] for r in entries]),
        entry_opened=np.array([r[2] for r in entries]),entry_end=np.array([r[3] for r in entries]),
        hold_x=np.array([r[0] for r in holds],dtype=np.float32),hold_y=np.array([r[1] for r in holds]),
        hold_opened=np.array([r[2] for r in holds]),hold_end=np.array([r[3] for r in holds]),
        hold_t=np.array([r[4] for r in holds]),hold_episode=np.array([r[5] for r in holds]))
    meta=dict(names=names+STATE_NAMES,core_names=names,contract=contract,sources=sources,
        fidelity='HISTORICAL_OHLC_1M: unknown spread; adverse stop first on ambiguous minute; trailing updated at minute close',
        selection='Both sides every 30m, all outcomes; no probability/volume/entry filter')
    with cached.with_suffix('.tmp').open('wb') as handle:np.savez_compressed(handle,**arrays)
    cached.with_suffix('.tmp').replace(cached);manifest.write_text(dump(meta),encoding='utf8')
    return arrays,meta

def partitions(opened,ends,cut):
    return ends<cut,opened>=cut

class ProjectedRegressor:
    """Train-only constant-column removal, persisted unchanged for future inference."""
    def __init__(self,model,columns):self.model=model;self.columns=columns
    def predict(self,x):return self.model.predict(np.asarray(x,dtype=float)[:,self.columns])

def fit_head(x,y,opened,ends,cut,incumbent=None):
    fit,audit=partitions(opened,ends,cut)
    if fit.sum()<200 or audit.sum()<100:raise ValueError('Insufficient disjoint action training/audit rows')
    reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,min_samples_leaf=60,
        l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=42018)
    # One vote per episode, not one vote per minute of a long-lived position.
    # Open time groups also give equal aggregate weight to simultaneous market episodes.
    _,inv,counts=np.unique(opened[fit],return_inverse=True,return_counts=True)
    weights=1/counts[inv];weights*=len(weights)/weights.sum()
    # sklearn weighted binning cannot bin a constant column in the installed build.
    # Position age/best/ATR ratio are legitimately constant at entry. Fit-only removal.
    columns=[]
    for j in range(x.shape[1]):
        values=x[fit,j];values=values[np.isfinite(values)]
        if len(values)>1 and values.min()!=values.max():columns.append(j)
    if not columns:raise ValueError('No varying causal action features')
    with threadpool_limits(limits=TRAIN_THREADS):
        reg.fit(x[fit][:,columns],y[fit],sample_weight=weights);reg=ProjectedRegressor(reg,columns);pred=reg.predict(x[audit])
        baseline=np.average(y[fit],weights=weights);mse=float(np.mean((pred-y[audit])**2));base_mse=float(np.mean((baseline-y[audit])**2))
        old_mse=float(np.mean((incumbent.predict(x[audit])-y[audit])**2)) if incumbent is not None else None
    passed=mse<base_mse and (old_mse is None or mse<old_mse)
    metrics=dict(train_rows=int(fit.sum()),audit_rows=int(audit.sum()),cut=cut,max_training_outcome_time=float(ends[fit].max()),
        first_audit_episode=float(opened[audit].min()),mse=mse,constant_mse=base_mse,incumbent_mse=old_mse,
        passed=passed,used_features=len(columns),mean_target_r=float(y[audit].mean()),predicted_positive_count=int((pred>0).sum()),
        actual_mean_r_when_predicted_positive=float(y[audit][pred>0].mean()) if (pred>0).any() else None)
    return reg,metrics

def live_arrays(store):
    entries=[];holds=[]
    for id,opened,closed,raw,reward in store.db.execute('SELECT id,opened,closed,body,reward FROM policy_episodes WHERE closed IS NOT NULL AND quality="OBSERVED_QUOTES" ORDER BY opened,id'):
        body=json.loads(raw);entries.append((body['entry_vector'],reward,opened,closed))
        for t,f,y in store.db.execute('SELECT t,features,target_r FROM policy_states WHERE episode=? AND target_r IS NOT NULL ORDER BY t',(id,)):
            holds.append((json.loads(f),y,opened,closed))
    result={}
    for prefix,rows in [('entry',entries),('hold',holds)]:
        if rows:
            result.update({prefix+'_x':np.array([r[0] for r in rows],dtype=np.float32),prefix+'_y':np.array([r[1] for r in rows]),
                prefix+'_opened':np.array([r[2] for r in rows]),prefix+'_end':np.array([r[3] for r in rows])})
    return result

def run():
    DIRECTORY.mkdir(parents=True,exist_ok=True);started=time.time();store=Store();c=Settings(**store.get('settings',{}))
    try:return run_training(store,c,started)
    finally:store.db.close()

def run_training(store,c,started):
    from . import sequential_entry
    if sequential_entry.enabled(DIRECTORY.parent):
        # A fresh subprocess sees the active PAPER teacher without restarting the bot.
        # Never mix baseline quote labels into sequential-exit entry targets.
        import backend.multi_market.action_learning as learning
        return sequential_entry.run(store,c,started,learning)
    from . import entry_gate
    old=joblib.load(MODEL) if MODEL.exists() else {}
    gate_state=entry_gate.initialize(store,old,started)
    # Table creation is owned by Experience; an empty bootstrap has no live episodes.
    existing=store.db.execute("SELECT name FROM sqlite_master WHERE name='policy_episodes'").fetchone()
    live=live_arrays(store) if existing else {};live_count=len(live.get('entry_y',[]))
    if MODEL.exists() and (live_count<400 or live_count-store.get('action_last_attempt_rows',0)<100):
        # Publish current collection progress even when fitting is not due. Keep the
        # previous attempt and promotion dates intact; this is not a new evaluation.
        audit=entry_gate.prepare(store,c,old['names'],gate_state['after'],started) if existing else None
        support=audit.support() if audit is not None else None
        status=json.loads(REPORT.read_text(encoding='utf8')) if REPORT.exists() else dict(state='COLLECTING_ENTRY_AUDIT',**old.get('meta',{}))
        status['entry_gate_pending']=dict(version=entry_gate.VERSION,support=support,
            state='WAITING_TRAINING_CADENCE' if support and support['ready'] else 'COLLECTING_FRESH_AUDIT')
        write_report(status)
        return
    write_report(dict(state='PREPARING_HISTORY',started=started,live_episodes=live_count))
    data,meta=prepare_history(c);bundle=dict(names=meta['names'],core_names=meta['core_names'])
    if live_count>=100:
        unique=np.unique(live['entry_opened']);cut=float(unique[int(len(unique)*.7)])
        for k,v in live.items():data[k]=np.concatenate([data[k],v])
    else:
        unique=np.unique(data['entry_opened']);cut=float(unique[int(len(unique)*.7)])
    reports={}
    audit=entry_gate.prepare(store,c,meta['names'],gate_state['after'],started) if existing else None
    write_report(dict(state='TRAINING_ACTION_VALUES',started=started,live_episodes=live_count))
    for head in ('entry','hold'):
        if head=='entry' and (audit is None or not audit.support()['ready']):
            reports[head]=dict(passed=False,state='COLLECTING_FRESH_AUDIT',
                gate=dict(version=entry_gate.VERSION,passed=False,reasons=['INSUFFICIENT_FRESH_SUPPORT'],
                          support=audit.support() if audit is not None else None))
            bundle[head]=old.get(head)
            continue
        head_cut=min(cut,float(audit.signal_times.min())) if head=='entry' else cut
        model,metrics=fit_head(data[head+'_x'],data[head+'_y'],data[head+'_opened'],data[head+'_end'],head_cut,old.get(head))
        if head=='entry':
            # Entry audit features/outcomes never enter the fitted partition.
            if metrics.get('max_training_outcome_time',float('-inf'))>=audit.signal_times.min():
                raise ValueError('Entry promotion audit overlaps model fitting')
            frozen=DIRECTORY/'entry_candidate.joblib';temp=frozen.with_suffix('.tmp')
            joblib.dump(dict(entry=model,names=meta['names'],created=started,target='FIXED_BASELINE_CONTINUATION_NET_R'),temp)
            temp.replace(frozen)
            gate=entry_gate.evaluate(model,old.get(head),audit)
            metrics={**metrics,'predictive_passed':metrics['passed'],'passed':bool(metrics['passed'] and gate['passed']),
                     'gate':gate,'candidate_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest()}
            entry_gate.consume(store,gate_state,audit,dict(created=started,metrics=metrics,stage='AUDITED_BEFORE_PUBLICATION'))
        reports[head]=metrics
        bundle[head]=model if metrics['passed'] else old.get(head)
    attempted=time.time();promoted=[head for head in ('entry','hold') if reports[head]['passed']]
    previous_promotions=old.get('meta',{}).get('head_promoted_at',{})
    head_promoted_at={head:attempted if head in promoted else previous_promotions.get(head) for head in ('entry','hold')}
    known_promotions=[stamp for stamp in head_promoted_at.values() if stamp is not None]
    # Legacy `created` recorded every attempt, including rejection; it cannot date the active heads.
    bundle['meta']=dict(created=max(known_promotions) if known_promotions else None,last_attempt_at=attempted,
        head_promoted_at=head_promoted_at,promoted_heads=promoted,live_episodes=live_count,sources=meta['sources'],heads=reports,
        entry_active=bundle['entry'] is not None,hold_active=bundle['hold'] is not None,
        contract=meta['contract'],method='Expected net R under fixed baseline continuation; not optimal RL; PAPER only')
    temp=MODEL.with_suffix('.tmp');joblib.dump(bundle,temp);temp.replace(MODEL)
    store.set('action_last_attempt_rows',live_count)
    state='PROMOTED' if promoted else 'COLLECTING_ENTRY_AUDIT' if reports['entry'].get('state')=='COLLECTING_FRESH_AUDIT' else 'CANDIDATE_REJECTED'
    write_report(dict(state=state,**bundle['meta'],runtime_seconds=time.time()-started,feature_count=len(bundle['names']),
        historical_entry_rows=len(data['entry_y'])-live_count,history_fidelity=meta['fidelity']))

class Policy:
    def __init__(self):self.bundle=None;self.stamp=0
    def load(self):
        if MODEL.exists() and MODEL.stat().st_mtime!=self.stamp:
            self.bundle=joblib.load(MODEL);self.stamp=MODEL.stat().st_mtime
    def predict(self,head,features,p,price,now,atr):
        if not self.bundle or self.bundle.get(head) is None:return None
        v=vector(features,self.bundle['core_names'],p,price,now,atr)
        with threadpool_limits(limits=2):return float(self.bundle[head].predict(np.array([v],dtype=float))[0])
    def status(self):
        if not REPORT.exists():return dict(state='NOT_STARTED')
        status=json.loads(REPORT.read_text(encoding='utf8'))
        if status.get('state')=='READY' and status.get('heads') and 'last_attempt_at' not in status:
            # Clarify persisted legacy reports without rewriting history or inventing promotion dates.
            promoted=[head for head in ('entry','hold') if status['heads'].get(head,{}).get('passed')]
            status.update(state='PROMOTED' if promoted else 'CANDIDATE_REJECTED',
                last_attempt_at=status.get('created'),created=None,
                head_promoted_at={'entry':None,'hold':None},promoted_heads=promoted)
        return status

if __name__=='__main__':
    import msvcrt
    DIRECTORY.mkdir(parents=True,exist_ok=True);lock=(DIRECTORY/'run.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit(0)
    try:
        # Persist custom estimator under its importable module, never __main__.
        from backend.multi_market.action_learning import run as execute
        execute()
    except Exception as exc:write_report(dict(state='ERROR',error=type(exc).__name__+': '+str(exc)));raise
