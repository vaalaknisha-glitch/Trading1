import copy
import json
import numpy as np
import pytest
from backend.multi_market.config import Settings
from backend.multi_market.store import Store
from backend.multi_market.experience import new_episode
from backend.multi_market.exit_experience import ExitExperience,arrays
from backend.multi_market.exit_learning import ready_for_update


def fixture(tmp_path):
    store=Store(tmp_path/'state.sqlite');c=Settings(fee=0,slippage=0,max_hold_hours=1)
    p=new_episode('X','LONG',100,100,1,18000,c,{})
    p['initial_stop']=p['stop'];p['last_quote']=18300
    s=dict(symbol='X',t=18300,atr=1,features={'rsi':50})
    recorder=ExitExperience(store)
    return store,c,p,s,recorder

def test_causal_vectors_dedup_and_complete_outcomes(tmp_path):
    store,c,p,s,r=fixture(tmp_path);before=copy.deepcopy(p)
    r.observe(s,p,100,100,18300,['rsi','missing'],c)
    r.observe(s,p,100,100,18302,['rsi','missing'],c)
    assert len(r.pending)==1 and p==before
    record=next(iter(r.pending.values()));x=copy.deepcopy(record['x'])
    assert x[:2]==[50,None] and record['feature_t']<=record['t']
    # All branches stop on the next observed quote; labels are separate from features.
    r.tick(s,97,97,18304)
    assert r.status()['usable']==1
    body=json.loads(store.db.execute('SELECT body FROM exit_observations').fetchone()[0])
    assert body['x']==x and len(body['outcomes'])==4
    a=arrays(store,['rsi','missing'],record['contract'])
    assert np.isnan(a['x'][0,1]) and a['y'].shape==(1,4)
    store.db.close()

@pytest.mark.parametrize('kind',['gap','restart','future','stale','barrier'])
def test_ineligible_observations_never_train(tmp_path,kind):
    store,c,p,s,r=fixture(tmp_path)
    if kind=='future':s['t']=18600
    if kind=='stale':s['t']=18000
    if kind=='barrier':p['stop']=101
    r.observe(s,p,100,100,18300,['rsi'],c)
    if kind=='gap':r.tick(s,97,97,18320)
    if kind=='restart':r=ExitExperience(store)
    assert r.status()['usable']==0 and not r.pending
    store.db.close()

def test_future_path_changes_outcome_not_feature(tmp_path):
    records=[]
    for i,price in enumerate((97,96)):
        folder=tmp_path/str(i);folder.mkdir()
        store,c,p,s,r=fixture(folder)
        r.observe(s,p,100,100,18300,['rsi'],c)
        r.tick(s,price,price,18302)
        records.append(json.loads(store.db.execute('SELECT body FROM exit_observations').fetchone()[0]))
        store.db.close()
    assert records[0]['x']==records[1]['x']
    assert records[0]['outcomes']!=records[1]['outcomes']

def test_update_requires_fresh_groups_not_duplicated_states():
    assert not ready_for_update(None,0)
    assert not ready_for_update({'opened':np.ones(500)},0)
    a={'opened':np.repeat(np.arange(1,41),10)}
    assert ready_for_update(a,0)
    assert not ready_for_update(a,1)

@pytest.mark.parametrize('passed',[True,False])
def test_candidate_promoted_only_after_fresh_audit(tmp_path,monkeypatch,passed):
    import joblib
    import backend.multi_market.exit_learning as m
    import backend.multi_market.exit_experience as e
    from backend.multi_market.dynamic_exit import ACTIONS
    folder=tmp_path/'model';folder.mkdir()
    monkeypatch.setattr(m,'DIRECTORY',folder);monkeypatch.setattr(m,'MODEL',folder/'policy.joblib')
    monkeypatch.setattr(m,'REPORT',folder/'status.json');monkeypatch.setattr(m,'UPDATE_REPORT',folder/'retraining.json')
    old=dict(models={a:Constant(0) for a in ACTIONS[:-1]},names=['f'],meta={'active':False,'created':1})
    joblib.dump(old,m.MODEL);original=m.MODEL.read_bytes()
    database=tmp_path/'train.sqlite';Store(database).db.close()
    monkeypatch.setattr(m,'Store',lambda:Store(database))
    hist=dict(x=np.zeros((300,1)),y=np.zeros((300,4)),opened=np.arange(300),end=np.arange(300)+1)
    live=dict(x=np.zeros((400,1)),y=np.tile([0,1,0,0],(400,1)),opened=np.repeat(np.arange(1000,1040)*100,10),end=np.repeat(np.arange(1000,1040)*100+50,10))
    monkeypatch.setattr(m,'prepare',lambda c:(hist,dict(names=['f'],contract={})))
    monkeypatch.setattr(e,'arrays',lambda *a:live)
    def fit(x,y,opened,ends,cut,incumbent):
        assert cut>hist['end'].max() and np.all(ends[ends<cut]<opened[opened>=cut].min())
        return Constant(float(y.max())),dict(passed=passed)
    monkeypatch.setattr(m,'fit_head',fit)
    m.update()
    result=json.loads(m.UPDATE_REPORT.read_text())
    assert result['state']==('PROMOTED' if passed else 'CANDIDATE_REJECTED')
    if not passed:assert m.MODEL.read_bytes()==original
    else:assert joblib.load(m.MODEL)['meta']['active']
    db=Store(database);assert db.get('exit_audit_watermark')==live['end'].max();db.db.close()
    # Same observations cannot be evaluated again.
    m.update();assert json.loads(m.UPDATE_REPORT.read_text())['state']=='COLLECTING'

class Constant:
    def __init__(self,value):self.value=value
    def predict(self,x):return np.full(len(x),self.value)
