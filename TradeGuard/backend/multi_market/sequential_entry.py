"""Entry net-R targets under the active, frozen, sequential PAPER exit.

Versioned counterfactual labels never mix with baseline quote episodes. A candidate
is frozen before its prospective economic audit; the incumbent runs throughout.
"""
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import joblib
import numpy as np

from . import entry_gate
from .aligned_entry import atomic_json, feature_cache, sha, teacher_cutoff
from .config import Settings
from .experience import STATE_NAMES, new_episode, vector
from .sequential_exit import MarketPath, BatchedPolicy, IncompletePath, UnsupportedDecision, check_tradable, rollouts
from .store import dump

TARGET = 'SEQUENTIAL_EXIT_NET_R_V1'
FIDELITY = 'HISTORICAL_1M_OHLC'
SAMPLING_SECONDS = 1800


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def enabled(home):
    control = home/'paper_exit/control.json'
    return control.exists() and bool(read(control).get('enabled'))


def active(home, settings):
    """Include ALL data inspected in selecting the exit, not only its fit cutoff."""
    activation = read(home/'paper_exit/activation.json')
    version = activation['version']
    if activation.get('mode') != 'SEQUENTIAL_PAPER' or len(version) != 64 or any(c not in '0123456789abcdef' for c in version):
        raise ValueError('Active sequential exit identity unavailable')
    path = home/'paper_exit/versions'/f'{version}.joblib'
    if sha(path) != version:
        raise ValueError('Active exit archive hash mismatch')
    bundle = joblib.load(path)
    experiment = Path(activation['experiment'])
    manifest = read(experiment/'manifest.json')
    summary = read(experiment/'summary.json')
    if summary.get('candidate_sha256') != version or not manifest.get('sources'):
        raise ValueError('Active exit selection provenance unavailable')
    contract = {k:settings.model_dump()[k] for k in entry_gate.CONTRACT}
    if bundle['meta']['contract'] != contract:
        raise ValueError('Entry and active exit execution contracts differ')
    cutoff = max(teacher_cutoff(bundle), max(float(s['end']) for s in manifest['sources']),
                 float(activation.get('audit',{}).get('last_entry') or 0) + settings.max_hold_hours*3600)
    return dict(version=version,cutoff=cutoff,contract=contract,names=bundle['names'],path=str(path)), bundle


def implementation():
    from .sequential_exit_training import dependencies
    return {**dependencies(), 'sequential_entry.py':sha(Path(__file__)),
            'entry_gate.py':sha(Path(entry_gate.__file__))}


def entry_pair(market, index, config, policy, symbol):
    """Both sides share available context, but own independent position states."""
    t = float(market.times[index])
    start = int(np.searchsorted(market.minutes[:,0],t))
    if start >= len(market.minutes) or market.minutes[start,0] != t:
        raise IncompletePath('Entry minute unavailable')
    features, atr, feature_t = market.context(start)
    if feature_t != t:
        raise IncompletePath('Entry feature not closed at scheduled time')
    price = float(market.minutes[start,1])
    check_tradable(price,atr,config)
    positions = [new_episode(symbol,s,price,price,atr,t,config,features) for s in ('LONG','SHORT')]
    xs = [vector(features,market.names,p,price,t,atr) for p in positions]
    outcomes = rollouts(market,positions,start,policy)
    return dict(x=xs,rewards=[o['reward'] for o in outcomes],opened=t,
                end=t+config.max_hold_hours*3600,reasons=[o['reason'] for o in outcomes])


def freeze_sources(root, home, after, asof, horizon):
    """A resumable immutable input batch. Never download or use open candles."""
    root.mkdir(parents=True,exist_ok=True)
    manifest = root/'sources.json'
    if manifest.exists():
        data = read(manifest)
        for s in data['sources']:
            if sha(root/'sources'/s['file']) != s['sha256']:
                raise ValueError('Frozen candle source changed')
        return data
    folder = root/'sources';folder.mkdir(exist_ok=True)
    sources=[];excluded={}
    for file in sorted((home/'candles').glob('*.npy')):
        target=folder/file.name
        # A partial freeze resumes existing files rather than replacing them.
        if not target.exists():
            minutes=np.load(file)
            minutes=minutes[minutes[:,0]+60<=asof]
            if not len(minutes) or minutes[-1,0]+60<=after+horizon:
                continue
            if np.any(np.diff(minutes[:,0])!=60):
                excluded[file.stem]='GAPPED_SOURCE';continue
            with target.with_suffix('.tmp').open('wb') as h:np.save(h,minutes)
            target.with_suffix('.tmp').replace(target)
        minutes=np.load(target)
        sources.append(dict(file=file.name,sha256=sha(target),start=float(minutes[0,0]),end=float(minutes[-1,0]+60)))
    data=dict(asof=asof,after=after,sources=sources,excluded=excluded)
    atomic_json(manifest,data)
    return data


def collect(root, home, meta, settings, policy, after, asof, progress, *, batch=None):
    """Checkpoint each complete pair; absent/corrupt evidence is never zero reward."""
    root.mkdir(parents=True,exist_ok=True)
    batch=root/(batch or 'batch')
    source_data=freeze_sources(batch,home,after,asof,settings.max_hold_hours*3600)
    with sqlite3.connect(root/'labels.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS pairs(symbol TEXT,t REAL,body TEXT,error TEXT,PRIMARY KEY(symbol,t))')
        for source in source_data['sources']:
            symbol=Path(source['file']).stem
            done={r[0] for r in db.execute('SELECT t FROM pairs WHERE symbol=?',(symbol,))}
            start=max(after,source['start']+3*86400)
            schedule=np.arange((start//SAMPLING_SECONDS+1)*SAMPLING_SECONDS,
                               source['end']-settings.max_hold_hours*3600+1,SAMPLING_SECONDS)
            pending=[t for t in schedule if t not in done]
            if not pending:continue
            progress('PREPARING_ALIGNED_ENTRY',symbol=symbol,completed_pairs=db.execute('SELECT count(*) FROM pairs').fetchone()[0])
            minutes,times,x=feature_cache(batch,source,meta)
            market=MarketPath(minutes,times,x,meta['names'])
            for t in pending:
                index=int(np.searchsorted(times,t));body=None;error=None
                try:
                    if index>=len(times) or times[index]!=t:raise IncompletePath('Missing closed entry features')
                    body=entry_pair(market,index,settings,policy,symbol)
                except (IncompletePath,UnsupportedDecision) as exc:error=str(exc)
                with db:db.execute('INSERT INTO pairs VALUES (?,?,?,?)',(symbol,float(t),dump(body) if body else None,error))
        rows=db.execute('SELECT symbol,t,body FROM pairs WHERE body IS NOT NULL ORDER BY t,symbol').fetchall()
        excluded=dict(db.execute('SELECT error,count(*) FROM pairs WHERE body IS NULL GROUP BY error').fetchall())
    excluded.update(source_data['excluded'])
    bodies=[json.loads(r[2]) for r in rows]
    width=len(meta['names'])+len(STATE_NAMES)
    return dict(x=np.asarray([x for b in bodies for x in b['x']],dtype=float).reshape(-1,width),
                y=np.asarray([b['rewards'] for b in bodies],dtype=float).reshape(-1,2),
                times=np.asarray([r[1] for r in rows],dtype=float),keys=[(r[0],r[1]) for r in rows],
                ends=np.asarray([b['end'] for b in bodies],dtype=float),excluded=excluded,
                asof=float(source_data['asof']))


def as_audit(data, settings):
    return entry_gate.Audit(data['x'],data['y'],data['times'],data['keys'],data['asof'],
                           max(21600.,settings.max_hold_hours*3600),data['excluded'],TARGET)


def rough_support(home, after, asof, settings):
    """Cheap upper bound only; actual clean pairs determine the eventual gate."""
    keys=[];times=[]
    horizon=settings.max_hold_hours*3600
    for file in sorted((home/'candles').glob('*.npy')):
        a=np.load(file,mmap_mode='r')
        if not len(a):continue
        start=max(after,float(a[0,0])+3*86400)
        ts=np.arange((start//1800+1)*1800,min(asof,float(a[-1,0]+60))-horizon+1,1800)
        keys.extend((file.stem,float(t)) for t in ts);times.extend(ts)
    audit=entry_gate.Audit(np.empty((0,0)),np.empty((0,2)),np.asarray(times),keys,asof,max(21600.,horizon),{})
    return {**audit.support(),'estimated':True}


def train_candidate(root, data, meta, old, settings, learning):
    unique=np.unique(data['times'])
    if len(unique)<2:return None
    cut=float(unique[int(len(unique)*.7)])
    opened=np.repeat(data['times'],2);ends=np.repeat(data['ends'],2)
    fit,audit=learning.partitions(opened,ends,cut)
    if fit.sum()<200 or audit.sum()<100:return None
    model,metrics=learning.fit_head(data['x'],data['y'].ravel(),opened,ends,cut,old.get('entry'))
    candidate=dict(entry=model,core_names=meta['names'],names=meta['names']+STATE_NAMES,
                   meta=dict(target=TARGET,exit_version=meta['version'],metrics=metrics,
                             training_rows=len(opened),outcomes_through=float(ends.max()),fidelity=FIDELITY))
    temp=root/'candidate.tmp';joblib.dump(candidate,temp);temp.replace(root/'candidate.joblib')
    info=dict(candidate_sha256=sha(root/'candidate.joblib'),frozen_at=time.time(),**candidate['meta'])
    # This fresh, forward boundary is fixed even when fitting/audit resumes later.
    info['audit_after']=max(info['frozen_at'],data['asof'],info['outcomes_through'])
    atomic_json(root/'candidate.json',info)
    return info


def publication_allowed(home, settings, meta, model_path, incumbent_sha):
    if not enabled(home):return False
    try:current,_=active(home,settings)
    except (ValueError,KeyError,FileNotFoundError):return False
    return current['version']==meta['version'] and current['contract']==meta['contract'] and (
        sha(model_path) if model_path.exists() else None)==incumbent_sha


def run(store, settings, started, learning):
    home=learning.DIRECTORY.parent
    activation=home/'paper_exit/activation.json'
    if activation.exists() and read(activation).get('mode')=='RULE':
        # Exits follow the rule without AI: there is no exit model to align entry labels with. The current entry model stays.
        old=joblib.load(learning.MODEL) if learning.MODEL.exists() else {}
        learning.write_report({**old.get('meta',{}),'state':'PAUSED_RULE_EXIT','updated':time.time(),
                               'note':'Entry retraining waits while exits use the rule without AI'})
        return
    meta,teacher=active(home,settings)
    deps=implementation()
    identity=hashlib.sha256(dump(dict(meta=meta,implementation=deps,rules=entry_gate.RULES,target=TARGET)).encode()).hexdigest()
    base=home/'sequential_entry'/identity;base.mkdir(parents=True,exist_ok=True)
    state_path=base/'state.json'
    state=read(state_path) if state_path.exists() else dict(attempt=1,after=meta['cutoff'])
    root=base/f"attempt-{state['attempt']:04d}";root.mkdir(exist_ok=True)
    old=joblib.load(learning.MODEL) if learning.MODEL.exists() else {}
    if old and (old.get('core_names')!=meta['names'] or old.get('names')!=meta['names']+STATE_NAMES):
        raise ValueError('Incumbent entry feature schema differs from active exit')
    alignment=dict(version=meta['version'],target=TARGET,fidelity=FIDELITY,teacher_cutoff=meta['cutoff'],
                   training_rows=0,active_entry_aligned=old.get('meta',{}).get('entry_exit_version')==meta['version'])

    def progress(status,**extra):
        learning.write_report({**old.get('meta',{}),'state':status,'aligned_exit':dict(alignment),
            'updated':time.time(),'runtime_seconds':time.time()-started,**extra})

    if started<state.get('retry_after',0):
        alignment['training_rows']=state.get('training_rows',0)
        progress('CANDIDATE_REJECTED',heads={**old.get('meta',{}).get('heads',{}),'entry':state['metrics']},
                 retry_after=state['retry_after'],last_attempt_at=state['attempted_at'],promoted_heads=[])
        return
    manifest_path=root/'manifest.json'
    if not manifest_path.exists():
        from .sequential_exit_training import snapshot
        snapshot(Path(meta['path']),root/'teacher.joblib')
        if learning.MODEL.exists():snapshot(learning.MODEL,root/'incumbent.joblib')
        atomic_json(manifest_path,dict(**meta,implementation=deps,created=started,settings=settings.model_dump(),
                    incumbent_sha256=sha(root/'incumbent.joblib') if (root/'incumbent.joblib').exists() else None))
    manifest=read(manifest_path)
    if manifest['implementation']!=deps or sha(root/'teacher.joblib')!=meta['version']:
        raise ValueError('Frozen entry protocol or exit teacher changed')
    frozen_incumbent=root/'incumbent.joblib'
    if (sha(frozen_incumbent) if frozen_incumbent.exists() else None)!=manifest['incumbent_sha256']:
        raise ValueError('Frozen incumbent changed')
    incumbent=joblib.load(root/'incumbent.joblib') if (root/'incumbent.joblib').exists() else {}
    policy=BatchedPolicy(joblib.load(root/'teacher.joblib'))
    candidate_path=root/'candidate.json'
    if not candidate_path.exists():
        data=collect(root/'train',home,meta,settings,policy,meta['cutoff'],manifest['created'],progress)
        alignment['training_rows']=len(data['x'])
        progress('TRAINING_ALIGNED_ENTRY')
        info=train_candidate(root,data,meta,incumbent,settings,learning)
        if info is None:
            progress('COLLECTING_ALIGNED_TRAINING',excluded=data['excluded'])
            # No evaluation occurred. Retry with newer frozen sources after six hours.
            if started-manifest['created']>=21600:
                atomic_json(state_path,dict(attempt=state['attempt']+1,after=state['after']))
            return
    info=read(candidate_path)
    if sha(root/'candidate.joblib')!=info['candidate_sha256']:raise ValueError('Entry candidate changed after freeze')
    alignment.update(training_rows=info['training_rows'],audit_after=info['audit_after'])
    if not info['metrics']['passed']:
        # Do not spend a fresh economic audit on a candidate already disqualified
        # by the unchanged predictive gate. No prospective outcomes are inspected.
        metrics={**info['metrics'],'predictive_passed':False,'passed':False,
                 'gate':dict(passed=False,state='NOT_RUN',reasons=['PREDICTIVE_CHECK_FAILED'])}
        atomic_json(root/'result.json',dict(metrics=metrics,promoted=False,fresh_audit_consumed=False))
        retry_after=max(info['frozen_at'],info['outcomes_through'])+21600
        atomic_json(state_path,dict(attempt=state['attempt']+1,after=state['after'],retry_after=retry_after,
                    metrics=metrics,attempted_at=info['frozen_at'],training_rows=info['training_rows']))
        progress('CANDIDATE_REJECTED',heads={**old.get('meta',{}).get('heads',{}),'entry':metrics},
                 retry_after=retry_after,last_attempt_at=info['frozen_at'],promoted_heads=[])
        return
    support=rough_support(home,info['audit_after'],started,settings)
    pending=dict(state='COLLECTING_FRESH_AUDIT',support=support)
    progress('COLLECTING_ALIGNED_AUDIT',entry_gate_pending=pending)
    result_path=root/'result.json'
    if not result_path.exists():
        if not support['ready']:return
        # Persist batch ID first: interruption resumes exactly the same frozen input.
        pending_path=root/'audit_batch.json'
        if not pending_path.exists():atomic_json(pending_path,dict(asof=started))
        audit_time=read(pending_path)['asof']
        data=collect(root/'audit',home,meta,settings,policy,info['audit_after'],audit_time,progress,batch=str(int(audit_time)))
        audit=as_audit(data,settings)
        if not audit.support()['ready']:
            progress('COLLECTING_ALIGNED_AUDIT',entry_gate_pending=dict(state='COLLECTING_FRESH_AUDIT',support=audit.support()))
            pending_path.unlink();return
        model=joblib.load(root/'candidate.joblib')
        gate=entry_gate.evaluate(model['entry'],incumbent.get('entry'),audit)
        metrics={**info['metrics'],'predictive_passed':info['metrics']['passed'],
                 'passed':bool(info['metrics']['passed'] and gate['passed']),'gate':gate,
                 'candidate_sha256':info['candidate_sha256']}
        # Consumption persists BEFORE publishing. A failed publish resumes this exact
        # decision and candidate, never re-tunes against already-inspected outcomes.
        result=dict(metrics=metrics,audited_at=time.time(),audit_asof=audit.asof,exit_version=meta['version'])
        atomic_json(result_path,result)
    result=read(result_path);metrics=result['metrics']
    promoted=False
    current_settings=Settings(**store.get('settings',settings.model_dump()))
    allowed=publication_allowed(home,current_settings,meta,learning.MODEL,manifest['incumbent_sha256'])
    if metrics['passed'] and allowed:
        model=joblib.load(root/'candidate.joblib');stamp=result['audited_at']
        bundle={**old,'entry':model['entry'],'names':model['names'],'core_names':model['core_names']}
        dates={**old.get('meta',{}).get('head_promoted_at',{}),'entry':stamp}
        bundle['meta']={**old.get('meta',{}),'entry_exit_version':meta['version'],'entry_target':TARGET,
            'entry_fidelity':FIDELITY,'created':stamp,'last_attempt_at':stamp,'head_promoted_at':dates,
            'method':'Entry: frozen sequential PAPER exit net R; hold: retained legacy baseline head',
            'promoted_heads':['entry'],'entry_active':True,'hold_active':old.get('hold') is not None,
            'heads':{**old.get('meta',{}).get('heads',{}),'entry':metrics}}
        temp=learning.MODEL.with_suffix('.tmp');joblib.dump(bundle,temp);temp.replace(learning.MODEL)
        promoted=True;old=bundle;alignment['active_entry_aligned']=True
    # A crash immediately after publication is recognizable without rewriting a model.
    if old.get('meta',{}).get('head_promoted_at',{}).get('entry')==result['audited_at']:
        promoted=True
    if metrics['passed'] and not promoted:
        metrics={**metrics,'passed':False,'validation_passed':True,'publication_blocked':True,
                 'gate':{**metrics['gate'],'reasons':metrics['gate'].get('reasons',[])+['ACTIVE_EXIT_OR_CONTRACT_OR_INCUMBENT_CHANGED']}}
        result['metrics']=metrics
    result['promoted']=promoted;atomic_json(result_path,result)
    atomic_json(state_path,dict(attempt=state['attempt']+1,after=result['audit_asof']))
    progress('PROMOTED' if promoted else 'CANDIDATE_REJECTED',
             heads={**old.get('meta',{}).get('heads',{}),'entry':metrics},
             last_attempt_at=result['audited_at'],promoted_heads=['entry'] if promoted else [])
