import copy
import json
import sqlite3
import numpy as np
import pytest
from backend.multi_market import aligned_entry as m
from backend.multi_market.config import Settings


class Teacher:
    def __init__(self,action='CLOSE'):self.action=action;self.seen=[]
    def decide(self,f,p,price,now,atr,**kw):
        assert kw['research'] is True
        self.seen.append((now,dict(f),price))
        return dict(action=self.action)

def data():
    minutes=np.zeros((30,8));minutes[:,0]=np.arange(30)*60
    minutes[:,1:5]=100
    times=np.arange(5,30,5)*60
    x=np.column_stack([np.full(len(times),.01),np.arange(len(times))+1.])
    return minutes,times,x,['f_5m_atr_fraction','feature']

@pytest.mark.parametrize('side,d',[('LONG',1),('SHORT',-1)])
def test_dynamic_label_costs_and_closed_feature_only(side,d):
    minutes,times,x,names=data();teacher=Teacher();c=Settings(max_hold_hours=.2)
    minutes[10,1]=101
    r=m.replay_episode(minutes,times,x,names,0,side,c,teacher,0)
    assert teacher.seen==[(600,{'f_5m_atr_fraction':.01,'feature':2.},101)]
    assert r['closed']==600 and r['reason']=='LEARNED_EXIT'
    entry=100*(1+d*c.slippage);exit_price=101*(1-d*c.slippage)
    assert r['reward']==pytest.approx((d*(exit_price-entry)-(entry+exit_price)*c.fee)/2)
    assert r['entry'][1]==1

def test_old_stop_before_teacher_cannot_be_rescued():
    minutes,times,x,names=data();teacher=Teacher('RIDE');minutes[10,1:5]=95
    r=m.replay_episode(minutes,times,x,names,0,'LONG',Settings(max_hold_hours=.2),teacher,0)
    assert r['reason']=='STOP' and not teacher.seen

def test_future_path_changes_label_not_entry_or_early_decision():
    minutes,times,x,names=data();teacher=Teacher('RIDE');c=Settings(max_hold_hours=.2)
    a=m.replay_episode(minutes,times,x,names,0,'LONG',c,teacher,0)
    first=copy.deepcopy(teacher.seen[0]);teacher=Teacher('RIDE')
    minutes[11:,1:5]=96
    b=m.replay_episode(minutes,times,x,names,0,'LONG',c,teacher,0)
    assert a['entry']==b['entry'] and teacher.seen[0]==first
    assert a['reward']!=b['reward']

def test_missing_horizon_gap_and_teacher_cutoff_excluded():
    minutes,times,x,names=data();c=Settings(max_hold_hours=.2)
    assert m.replay_episode(minutes,times,x,names,0,'LONG',c,Teacher(),300) is None
    assert m.replay_episode(minutes[:10],times,x,names,0,'LONG',c,Teacher(),0) is None
    minutes[8,0]+=1
    assert m.replay_episode(minutes,times,x,names,0,'LONG',c,Teacher(),0) is None

def test_cutoff_covers_retrained_teacher_and_requires_provenance():
    assert m.teacher_cutoff({'meta':{'sources':[{'end':10}],'observed_until':20}})==20
    with pytest.raises(ValueError):m.teacher_cutoff({'meta':{}})

def test_resume_never_repeats_completed_episode(tmp_path,monkeypatch):
    import joblib
    root=tmp_path;meta=dict(version=m.VERSION,settings=Settings(max_hold_hours=.2).model_dump(),names=['f_5m_atr_fraction'],
        sources=[{'file':'X.npy'}],sampling_seconds=1800,teacher_cutoff=0)
    joblib.dump({},root/'exit_teacher.joblib')
    monkeypatch.setattr(m,'freeze',lambda root:meta);monkeypatch.setattr(m,'verify_frozen',lambda *a:None)
    minutes=np.zeros((5000,8));minutes[:,0]=np.arange(5000)*60;times=np.array([270000.,271800.]);x=np.ones((2,1))
    monkeypatch.setattr(m,'feature_cache',lambda *a:(minutes,times,x))
    calls=[]
    def episode(minutes,times,x,names,index,side,*args):
        calls.append((index,side));return dict(entry=[1],reward=index,opened=float(times[index]),closed=float(times[index]+60))
    monkeypatch.setattr(m,'replay_episode',episode)
    monkeypatch.setattr(m,'train_candidate',lambda *a:dict(state='EVALUATED_NOT_DEPLOYED'))
    m.run(root,max_episodes=1);assert calls==[(0,'LONG')]
    m.run(root);assert calls==[(0,'LONG'),(0,'SHORT'),(1,'LONG'),(1,'SHORT')]
    with sqlite3.connect(root/'checkpoint.sqlite') as db:assert db.execute('select count(*) from episodes').fetchone()[0]==4
    m.run(root);assert len(calls)==4
    meta['sampling_seconds']=900
    with pytest.raises(ValueError,match='protocol mismatch'):m.run(root)

def test_changed_frozen_source_rejected(tmp_path):
    (tmp_path/'sources').mkdir();(tmp_path/'sources/X.npy').write_bytes(b'data')
    (tmp_path/'exit_teacher.joblib').write_bytes(b'model');m.atomic_json(tmp_path/'settings.json',{})
    meta=dict(version=m.VERSION,implementation_sha256=m.sha(m.Path(m.__file__)),teacher_sha256=m.sha(tmp_path/'exit_teacher.joblib'),settings={},sources=[dict(file='X.npy',sha256=m.sha(tmp_path/'sources/X.npy'))])
    m.verify_frozen(tmp_path,meta)
    (tmp_path/'sources/X.npy').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Frozen source changed'):m.verify_frozen(tmp_path,meta)
