import copy
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from backend.multi_market import sequential_entry as m, entry_gate, action_learning
from backend.multi_market.config import Settings
from backend.multi_market.experience import STATE_NAMES
from backend.multi_market.sequential_exit import MarketPath, IncompletePath, UnsupportedDecision


def constant(value):
    return DummyRegressor(strategy='constant',constant=value).fit([[0]],[value])


def market():
    minutes=np.zeros((60,8));minutes[:,0]=np.arange(60)*60;minutes[:,1:5]=100
    times=np.arange(300,3600,300,dtype=float)
    names=['f_5m_atr_fraction','marker','missing_flow']
    x=np.column_stack([np.full(len(times),.01),np.arange(len(times)),np.full(len(times),np.nan)])
    return MarketPath(minutes,times,x,names)


class Teacher:
    def __init__(self,action='CLOSE'):self.action=action;self.seen=[]
    def decide(self,f,p,price,now,atr,**kwargs):
        self.seen.append((now,copy.deepcopy(f)))
        return dict(action=self.action) if self.action else None


def test_entry_targets_use_sequential_exit_costs_and_keep_missing_features():
    path=market();teacher=Teacher();c=Settings(max_hold_hours=.5)
    path.minutes[10,1:5]=100.5
    r=m.entry_pair(path,0,c,teacher,'TEST')
    assert r['reasons']==['LEARNED_EXIT','LEARNED_EXIT']
    assert [t for t,f in teacher.seen]==[600,600]
    assert r['rewards'][0]>0 and r['rewards'][1]<0
    assert np.isnan(r['x'][0][2]) and np.isnan(r['x'][1][2])
    assert r['end']==2100 # Purge full horizon, even though both closed at 600.
    no_cost=m.entry_pair(path,0,Settings(max_hold_hours=.5,fee=0,slippage=0),Teacher(),'TEST')
    assert np.all(np.asarray(r['rewards'])<no_cost['rewards'])


def test_future_changes_labels_not_entry_features_deterministic():
    p=market();c=Settings(max_hold_hours=.5)
    a=m.entry_pair(p,0,c,Teacher(),'TEST')
    p.minutes[10,1:5]=100.5
    b=m.entry_pair(p,0,c,Teacher(),'TEST')
    np.testing.assert_equal(a['x'],b['x'])
    assert a['rewards']!=b['rewards']
    np.testing.assert_equal(b,m.entry_pair(p,0,c,Teacher(),'TEST'))


def test_unavailable_teacher_or_gapped_path_is_not_baseline_or_zero():
    with pytest.raises(UnsupportedDecision):m.entry_pair(market(),0,Settings(max_hold_hours=.5),Teacher(None),'TEST')
    p=market();p.minutes=np.delete(p.minutes,20,axis=0)
    with pytest.raises(IncompletePath):m.entry_pair(p,0,Settings(max_hold_hours=.5),Teacher(),'TEST')


def test_active_cutoff_includes_outer_audit_and_sources(tmp_path):
    c=Settings();exp=tmp_path/'experiment';exp.mkdir()
    versions=tmp_path/'paper_exit/versions';versions.mkdir(parents=True)
    bundle=dict(names=['f'],meta=dict(observed_until=100,contract={k:c.model_dump()[k] for k in entry_gate.CONTRACT}))
    file=tmp_path/'teacher';joblib.dump(bundle,file);version=m.sha(file);file.replace(versions/f'{version}.joblib')
    m.atomic_json(exp/'manifest.json',dict(sources=[dict(end=30000)]))
    m.atomic_json(exp/'summary.json',dict(candidate_sha256=version))
    m.atomic_json(tmp_path/'paper_exit/activation.json',dict(version=version,mode='SEQUENTIAL_PAPER',experiment=str(exp),audit=dict(last_entry=10000)))
    meta,_=m.active(tmp_path,c)
    assert meta['cutoff']==31600
    with pytest.raises(ValueError,match='contracts differ'):m.active(tmp_path,Settings(fee=.001))


def test_freeze_excludes_open_and_gapped_candles_and_reuses_cache(tmp_path):
    home=tmp_path/'home';folder=home/'candles';folder.mkdir(parents=True)
    a=market().minutes;np.save(folder/'TEST.npy',a)
    np.save(folder/'GAPPED.npy',np.delete(a,10,axis=0))
    root=tmp_path/'batch';f=m.freeze_sources(root,home,300,3000,1800)
    assert f['sources'][0]['end']==3000
    assert f['excluded']=={'GAPPED':'GAPPED_SOURCE'}
    np.save(folder/'TEST.npy',np.zeros_like(a))
    assert m.freeze_sources(root,home,300,3600,1800)==f


def test_train_purges_full_outcomes_and_freezes_before_fresh_audit(tmp_path,monkeypatch):
    c=Settings(max_hold_hours=1);times=np.arange(500)*1800.;ends=times+3600
    data=dict(times=times,ends=ends,x=np.zeros((1000,7)),y=np.zeros((500,2)),asof=float(ends.max()))
    calls=[]
    def fit(x,y,opened,finished,cut,incumbent):
        calls.append(cut)
        assert (finished[opened<cut][:-4]<cut).all()
        np.testing.assert_equal(finished,np.repeat(ends,2))
        return constant(.2),dict(passed=True)
    learning=SimpleNamespace(partitions=action_learning.partitions,fit_head=fit)
    monkeypatch.setattr(m.time,'time',lambda:1000000.)
    info=m.train_candidate(tmp_path,data,dict(names=['f'],version='v'),{},c,learning)
    assert calls==[times[350]]
    assert info['audit_after']==1000000.
    assert info['candidate_sha256']==m.sha(tmp_path/'candidate.joblib')


@pytest.fixture
def workflow(tmp_path,monkeypatch):
    home=tmp_path/'home';directory=home/'action_learning';directory.mkdir(parents=True)
    model=directory/'policy.joblib';teacher=home/'teacher.joblib';joblib.dump({},teacher)
    version=m.sha(teacher);c=Settings()
    meta=dict(version=version,cutoff=100.,contract={k:c.model_dump()[k] for k in entry_gate.CONTRACT},names=['f'],path=str(teacher))
    old=dict(entry=constant(.1),hold=constant(7),core_names=['f'],names=['f']+STATE_NAMES,
             meta=dict(head_promoted_at=dict(entry=1,hold=2),entry_active=True,hold_active=True))
    joblib.dump(old,model)
    monkeypatch.setattr(m,'active',lambda *a:(meta,{}));monkeypatch.setattr(m,'enabled',lambda *a:True)
    monkeypatch.setattr(m,'implementation',lambda:{'fixed':'code'})
    clock=[1000000.];monkeypatch.setattr(m.time,'time',lambda:clock[0])
    calls=dict(fit=0,gate=0,collect=0);reports=[]
    def collect(root,*args,**kwargs):
        calls['collect']+=1
        if root.name=='train':times=np.arange(500)*1800.+200
        else:times=np.arange(120)*1800.+1000200
        n=len(times)
        return dict(x=np.zeros((n*2,7)),y=np.ones((n,2)),times=times,ends=times+21600,
                    keys=[('TEST',float(t)) for t in times],asof=clock[0],excluded={})
    monkeypatch.setattr(m,'collect',collect)
    def fit(*args):calls['fit']+=1;return constant(.5),dict(passed=True)
    learning=SimpleNamespace(DIRECTORY=directory,MODEL=model,write_report=lambda v:reports.append(copy.deepcopy(v)),
                             partitions=action_learning.partitions,fit_head=fit)
    ready=[False];monkeypatch.setattr(m,'rough_support',lambda *args:dict(ready=ready[0]))
    passes=[True]
    def gate(*args):
        calls['gate']+=1
        assert args[2].outcome_contract==m.TARGET
        return dict(passed=passes[0])
    monkeypatch.setattr(entry_gate,'evaluate',gate)
    store=SimpleNamespace(get=lambda k,d:d)
    return SimpleNamespace(home=home,learning=learning,c=c,meta=meta,clock=clock,ready=ready,
                           passes=passes,calls=calls,reports=reports,store=store)


def test_waiting_keeps_incumbent_and_frozen_candidate_then_promotes_only_entry(workflow):
    w=workflow;before=m.sha(w.learning.MODEL)
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert m.sha(w.learning.MODEL)==before and w.calls['fit']==1 and w.calls['gate']==0
    w.clock[0]+=300000;w.ready[0]=True
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.calls['fit']==1 and w.calls['gate']==1
    bundle=joblib.load(w.learning.MODEL)
    assert bundle['entry'].predict([[0]])[0]==.5 and bundle['hold'].predict([[0]])[0]==7
    assert bundle['meta']['head_promoted_at']['hold']==2
    assert bundle['meta']['entry_exit_version']==w.meta['version']
    assert w.reports[-1]['state']=='PROMOTED'


def test_economic_failure_never_publishes_and_audit_consumed(workflow):
    w=workflow;before=m.sha(w.learning.MODEL);m.run(w.store,w.c,w.clock[0],w.learning)
    w.clock[0]+=300000;w.ready[0]=True;w.passes[0]=False
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert m.sha(w.learning.MODEL)==before
    states=list((w.home/'sequential_entry').glob('*/state.json'))
    assert m.read(states[0])['attempt']==2
    assert w.reports[-1]['state']=='CANDIDATE_REJECTED'


def test_active_exit_change_blocks_publication(workflow,monkeypatch):
    w=workflow;before=m.sha(w.learning.MODEL);m.run(w.store,w.c,w.clock[0],w.learning)
    w.clock[0]+=300000;w.ready[0]=True
    monkeypatch.setattr(m,'publication_allowed',lambda *args:False)
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.calls['gate']==1 and m.sha(w.learning.MODEL)==before
    assert w.reports[-1]['state']=='CANDIDATE_REJECTED'
    assert w.reports[-1]['heads']['entry']['passed'] is False


def test_publication_checks_exit_settings_and_incumbent(workflow,monkeypatch):
    w=workflow;original=m.sha(w.learning.MODEL)
    assert m.publication_allowed(w.home,w.c,w.meta,w.learning.MODEL,original)
    changed={**w.meta,'version':'changed'};monkeypatch.setattr(m,'active',lambda *a:(changed,{}))
    assert not m.publication_allowed(w.home,w.c,w.meta,w.learning.MODEL,original)


def test_sequential_route_precedes_baseline_labels_and_cadence(tmp_path,monkeypatch):
    monkeypatch.setattr(action_learning,'DIRECTORY',tmp_path)
    monkeypatch.setattr(m,'enabled',lambda *args:True)
    monkeypatch.setattr(m,'run',lambda *args:'aligned')
    monkeypatch.setattr(action_learning,'live_arrays',lambda *args:pytest.fail('Baseline data used'))
    assert action_learning.run_training(None,Settings(),1)=='aligned'


def test_tampered_frozen_incumbent_cannot_be_used_for_audit(workflow):
    w=workflow;m.run(w.store,w.c,w.clock[0],w.learning)
    frozen=next((w.home/'sequential_entry').glob('*/attempt-0001/incumbent.joblib'))
    joblib.dump({'entry':constant(99)},frozen)
    w.clock[0]+=300000;w.ready[0]=True
    with pytest.raises(ValueError,match='Frozen incumbent changed'):
        m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.calls['gate']==0


def test_crash_after_audit_never_reevaluates_the_same_results(workflow,monkeypatch):
    w=workflow;m.run(w.store,w.c,w.clock[0],w.learning)
    w.clock[0]+=300000;w.ready[0]=True
    real_allowed=m.publication_allowed
    def crash(*args):raise RuntimeError('crash after saved audit')
    monkeypatch.setattr(m,'publication_allowed',crash)
    with pytest.raises(RuntimeError):m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.calls['gate']==1
    monkeypatch.setattr(m,'publication_allowed',real_allowed)
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.calls['gate']==1 and w.calls['fit']==1
    assert w.reports[-1]['state']=='PROMOTED'


def test_collection_resume_skips_completed_pairs(tmp_path,monkeypatch):
    path=market();shift=3*86400
    path.minutes[:,0]+=shift;path.times+=shift
    c=Settings(max_hold_hours=.5)
    sources=dict(asof=shift+3600,sources=[dict(file='TEST.npy',start=0,end=shift+3600)],excluded={})
    monkeypatch.setattr(m,'freeze_sources',lambda *args:sources)
    calls=[]
    def features(*args):
        calls.append(1)
        return path.minutes,path.times,path.x
    monkeypatch.setattr(m,'feature_cache',features)
    args=(tmp_path/'labels',tmp_path,dict(names=path.names),c,Teacher(),shift,shift+3600,lambda *a,**kw:None)
    first=m.collect(*args);second=m.collect(*args)
    assert len(calls)==1 and len(first['times'])==1
    np.testing.assert_equal(first['x'],second['x'])
    np.testing.assert_equal(first['y'],second['y'])


def test_entry_candidate_mse_failure_cannot_pass_economic_gate(workflow,monkeypatch):
    w=workflow
    w.learning.fit_head=lambda *a:(constant(.5),dict(passed=False))
    before=m.sha(w.learning.MODEL)
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert w.reports[-1]['state']=='CANDIDATE_REJECTED'
    w.clock[0]+=1000;w.ready[0]=True
    m.run(w.store,w.c,w.clock[0],w.learning)
    assert m.sha(w.learning.MODEL)==before
    assert w.calls['gate']==0 and w.calls['collect']==1
    assert w.reports[-1]['retry_after']>w.clock[0]
    assert w.reports[-1]['heads']['entry']['passed'] is False
