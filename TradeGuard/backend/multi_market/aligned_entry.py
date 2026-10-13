"""Resumable, isolated entry candidate for a frozen dynamic-exit teacher.

Never writes production models/settings, submits orders, or changes the running bot.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .config import HOME,Settings
from .store import dump
from .experience import new_episode,vector,close_r,STATE_NAMES
from .dynamic_exit import apply_action,target_hit
from .exit_learning import ExitPolicy,minute_step

ROOT=HOME/'aligned_entry_v1'
VERSION='FROZEN_DYNAMIC_EXIT_ENTRY_V1'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(dump(value),encoding='utf8');temp.replace(path)

def teacher_cutoff(bundle):
    meta=bundle['meta'];ends=[float(r['end']) for r in meta.get('sources',[])]
    if meta.get('observed_until') is not None:ends.append(float(meta['observed_until']))
    if not ends:raise ValueError('Teacher data cutoff unknown')
    return max(ends)

def replay_episode(minutes,times,x,names,index,side,c,teacher,cutoff):
    """Decide at a minute open, only after a feature candle has closed."""
    t=float(times[index]);start=int(np.searchsorted(minutes[:,0],t));length=int(c.max_hold_hours*60)
    path=minutes[start:start+length]
    if t<=cutoff:return None
    if len(path)!=length or not np.array_equal(path[:,0],t+np.arange(length)*60):return None
    if start==0:return None
    atrcol=names.index('f_5m_atr_fraction')
    f=dict(zip(names,x[index].tolist()));atr=float(x[index,atrcol]*minutes[start-1,4])
    if not np.isfinite(atr) or atr<=0:return None
    p=new_episode('HISTORY',side,path[0,1],path[0,1],atr,t,c,f)
    entry=vector(f,names,p,path[0,1],t,atr);actions={};result=None
    for row in path:
        now,op=row[:2];known=int(np.searchsorted(times,now,side='right')-1)
        if known<0:return None
        feature_close=int(np.searchsorted(minutes[:,0],times[known]))-1
        if feature_close<0:return None
        a=float(x[known,atrcol]*minutes[feature_close,4])
        if not np.isfinite(a) or a<=0:return None
        # Existing barrier crossed on the open cannot be rescued by a new action.
        if p['d']*(op-p['stop'])<=0:result=(close_r(p,op),'STOP');closed=now;break
        if target_hit(p,op):result=(close_r(p,p['target']),'TARGET');closed=now;break
        if now%300==0 and now-t>=300:
            f=dict(zip(names,x[known].tolist()))
            decision=teacher.decide(f,p,op,now,a,research=True)
            # Do not pretend an unsupported teacher state had a known baseline label.
            if decision is None:return None
            action=decision['action'];actions[action]=actions.get(action,0)+1
            if action=='CLOSE':result=(close_r(p,op),'LEARNED_EXIT');closed=now;break
            apply_action(p,action,op,a)
        result=minute_step(p,row,a)
        if result:closed=now+60;break
    if result is None:return None
    return dict(entry=entry,reward=float(result[0]),opened=t,closed=float(closed),reason=result[1],actions=actions)

def freeze(root):
    root.mkdir(parents=True,exist_ok=True);manifest=root/'manifest.json'
    if manifest.exists():return json.loads(manifest.read_text(encoding='utf8'))
    # Existing inputs are reused after interruption; no live model load in the loop.
    teacher=root/'exit_teacher.joblib'
    if not teacher.exists():
        temp=teacher.with_suffix('.tmp');temp.write_bytes((HOME/'dynamic_exit/policy.joblib').read_bytes());temp.replace(teacher)
    bundle=joblib.load(teacher);cutoff=teacher_cutoff(bundle)
    config_path=root/'settings.json'
    if not config_path.exists():
        db=sqlite3.connect(f'file:{(HOME/"state.sqlite").as_posix()}?mode=ro',uri=True)
        row=db.execute("SELECT v FROM kv WHERE k='settings'").fetchone();db.close()
        atomic_json(config_path,Settings(**(json.loads(row[0]) if row else {})).model_dump())
    c=Settings(**json.loads(config_path.read_text(encoding='utf8')))
    for k,v in bundle['meta']['contract'].items():
        if c.model_dump()[k]!=v:raise ValueError('Teacher execution contract mismatch: '+k)
    folder=root/'sources';folder.mkdir(exist_ok=True)
    inventory=root/'source_inventory.json'
    if not inventory.exists():atomic_json(inventory,sorted(p.name for p in (HOME/'candles').glob('*.npy')))
    sources=[]
    for name in json.loads(inventory.read_text(encoding='utf8')):
        target=folder/name
        if not target.exists():
            temp=target.with_suffix('.tmp');temp.write_bytes((HOME/'candles'/name).read_bytes());temp.replace(target)
        m=np.load(target)
        sources.append(dict(file=name,sha256=sha(target),start=float(m[0,0]),end=float(m[-1,0]+60)))
    meta=dict(version=VERSION,created=time.time(),teacher_sha256=sha(teacher),teacher_cutoff=cutoff,
        implementation_sha256=sha(Path(__file__)),
        settings=c.model_dump(),names=bundle['names'],sources=sources,sampling_seconds=1800,
        split='chronological 70/30 unique entry times; train outcomes end before audit start',
        target='Net R under frozen dynamic teacher, with modeled fees/slippage',
        fidelity='HISTORICAL_1M_OHLC, unknown spread; adverse stop first; minute-close trailing',
        limitations=['Not a quote-identical replay','Not portfolio PnL; overlapping counterfactual episodes',
            'Unsupported dynamic decision states excluded; no legacy hold fallback',
            'Research teacher is not proven profitable','No automatic deployment'])
    atomic_json(manifest,meta);return meta

def verify_frozen(root,meta):
    if meta['version']!=VERSION or sha(root/'exit_teacher.joblib')!=meta['teacher_sha256']:raise ValueError('Frozen teacher/protocol changed')
    if meta.get('implementation_sha256')!=sha(Path(__file__)):raise ValueError('Frozen replay implementation changed')
    if json.loads((root/'settings.json').read_text(encoding='utf8'))!=meta['settings']:raise ValueError('Frozen settings changed')
    for source in meta['sources']:
        if sha(root/'sources'/source['file'])!=source['sha256']:raise ValueError('Frozen source changed: '+source['file'])

def feature_cache(root,source,meta):
    from backend.ada_bot.evolution.features import build
    path=root/'features'/Path(source['file']).with_suffix('.npz');path.parent.mkdir(exist_ok=True)
    if path.exists():
        with np.load(path) as f:return f['minutes'],f['times'],f['x']
    minutes=np.load(root/'sources'/source['file'])
    if np.any(np.diff(minutes[:,0])!=60):raise ValueError('Source candle gap')
    aligned=np.flatnonzero(minutes[:,0]%3600==0)
    if not len(aligned):raise ValueError('No aligned history')
    minutes=minutes[aligned[0]:];times,x,names,_=build(minutes)
    if names!=meta['names']:raise ValueError('Feature schema mismatch')
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as h:np.savez_compressed(h,minutes=minutes,times=times,x=x)
    temp.replace(path);return minutes,times,x

def train_candidate(root,db,meta):
    import backend.multi_market.action_learning as learning
    learning.TRAIN_THREADS=2
    rows=db.execute('SELECT opened,closed,body FROM episodes WHERE body IS NOT NULL ORDER BY opened,symbol,side').fetchall()
    if len(rows)<400:return dict(state='INSUFFICIENT_DATA',rows=len(rows))
    times=np.asarray([r[0] for r in rows]);ends=np.asarray([r[1] for r in rows]);unique=np.unique(times)
    cut=float(unique[int(len(unique)*.7)]);bodies=[json.loads(r[2]) for r in rows]
    x=np.asarray([r['entry'] for r in bodies],dtype=float);y=np.asarray([r['reward'] for r in bodies])
    if (ends<cut).sum()<200 or (times>=cut).sum()<100:return dict(state='INSUFFICIENT_PURGED_DATA',rows=len(rows),cut=cut)
    model,metrics=learning.fit_head(x,y,times,ends,cut)
    audit=times>=cut
    with threadpool_limits(limits=2):pred=model.predict(x[audit])
    positive=pred>0
    result=dict(state='EVALUATED_NOT_DEPLOYED',created=time.time(),rows=len(rows),metrics=metrics,
        audit=dict(rows=int(audit.sum()),mean_net_r=float(y[audit].mean()),
            positive_predictions=int(positive.sum()),mean_net_r_selected=float(y[audit][positive].mean()) if positive.any() else None),
        teacher_sha256=meta['teacher_sha256'],feature_count=x.shape[1],deployed=False,
        interpretation='Entry predicts frozen dynamic continuation; audit episodes are not independent portfolio trades')
    bundle=dict(entry=model,core_names=meta['names'],names=meta['names']+STATE_NAMES,meta=result)
    temp=root/'candidate.tmp';joblib.dump(bundle,temp);temp.replace(root/'candidate.joblib')
    return result

def run(root=ROOT,max_episodes=None):
    started=time.time();meta=freeze(root);verify_frozen(root,meta)
    teacher=ExitPolicy();teacher.bundle=joblib.load(root/'exit_teacher.joblib')
    c=Settings(**meta['settings']);db=sqlite3.connect(root/'checkpoint.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS episodes(symbol TEXT,opened REAL,side TEXT,closed REAL,body TEXT,PRIMARY KEY(symbol,opened,side))')
    protocol_hash=hashlib.sha256(dump(meta).encode()).hexdigest()
    db.execute('CREATE TABLE IF NOT EXISTS identity(hash TEXT PRIMARY KEY)')
    previous=db.execute('SELECT hash FROM identity').fetchone()
    if previous and previous[0]!=protocol_hash:
        db.close();raise ValueError('Checkpoint protocol mismatch')
    db.execute('INSERT OR IGNORE INTO identity VALUES (?)',(protocol_hash,));db.commit()
    progress_path=root/'progress.json';done_path=root/'summary.json'
    if done_path.exists():
        db.close();return json.loads(done_path.read_text(encoding='utf8'))
    before=db.execute('SELECT count(*) FROM episodes').fetchone()[0];new=0
    def progress(state,**extra):
        atomic_json(progress_path,dict(state=state,updated=time.time(),protocol_sha256=protocol_hash,
            completed_episodes=db.execute('SELECT count(*) FROM episodes').fetchone()[0],
            eligible_labels=db.execute('SELECT count(*) FROM episodes WHERE body IS NOT NULL').fetchone()[0],
            resumed_from=before,new_episodes=new,run_seconds=time.time()-started,deployed=False,**extra))
    try:
        for source in meta['sources']:
            symbol=Path(source['file']).stem;progress('PREPARING_SOURCE',symbol=symbol)
            minutes,times,x=feature_cache(root,source,meta)
            indices=np.flatnonzero((times%meta['sampling_seconds']==0)&(times>meta['teacher_cutoff'])&
                (times>=minutes[0,0]+3*86400)&(times+c.max_hold_hours*3600<=minutes[-1,0]+60))
            for i in indices.tolist():
                for side in ('LONG','SHORT'):
                    key=(symbol,float(times[i]),side)
                    if db.execute('SELECT 1 FROM episodes WHERE symbol=? AND opened=? AND side=?',key).fetchone():continue
                    if max_episodes is not None and new>=max_episodes:progress('PAUSED_CHECKPOINT');return
                    result=replay_episode(minutes,times,x,meta['names'],i,side,c,teacher,meta['teacher_cutoff'])
                    with db:db.execute('INSERT INTO episodes VALUES (?,?,?,?,?)',(*key,result['closed'] if result else None,dump(result) if result else None))
                    new+=1
                    if new%10==0:progress('RELABELING',symbol=symbol,last_entry=float(times[i]))
            progress('SOURCE_COMPLETE',symbol=symbol)
        progress('TRAINING')
        result=train_candidate(root,db,meta)
        result.update(protocol_sha256=protocol_hash,teacher_cutoff=meta['teacher_cutoff'],runtime_seconds=time.time()-started)
        atomic_json(done_path,result);progress(result['state']);return result
    except Exception as exc:
        progress('ERROR',error=type(exc).__name__+': '+str(exc));raise
    finally:db.close()

if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser();parser.add_argument('--max-episodes',type=int);args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);lock=(ROOT/'run.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit('Aligned entry worker already running')
    try:run(max_episodes=args.max_episodes)
    finally:lock.close()
