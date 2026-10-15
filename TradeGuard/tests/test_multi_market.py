import json
import numpy as np
import pytest
from backend.multi_market.store import Store,clean
from backend.multi_market.config import Settings
from backend.multi_market.paper import Paper
from backend.multi_market.feeds import Feeds,book_metrics
from backend.multi_market.learning import labels,split,train,probabilities

@pytest.fixture
def store(tmp_path):
    s=Store(tmp_path/'state.sqlite');yield s;s.db.close()

def bars():
    m=np.zeros((60,8));m[:,0]=np.arange(60)*60;m[:,1:5]=100;m[:,2]=100.1;m[:,3]=99.9;return m

def test_label_future_path_and_ambiguity():
    m=bars();t=np.array([300]);p=np.array([100]);a=np.array([1])
    assert labels(m,t,p,a).tolist()==[2]
    m[4,2]=110 # signal candle cannot supply future label
    assert labels(m,t,p,a).tolist()==[2]
    m[5,2]=102;assert labels(m,t,p,a).tolist()==[1]
    m[5,3]=98;assert labels(m,t,p,a).tolist()==[-1]
    m[5,2]=100.1;assert labels(m,t,p,a).tolist()==[0]
    assert labels(m[:-30],t,p,a).tolist()==[-1]

def test_missing_minute_prevents_label():
    m=np.delete(bars(),8,axis=0)
    assert labels(m,np.array([300]),np.array([100]),np.array([1])).tolist()==[-1]

def test_store_labels_match_batch_and_idempotent(store):
    m=bars();m[8,3]=98
    store.sample('ADAUSDT',300,100,1,{'x':None});store.sample('ADAUSDT',300,100,1,{'x':99})
    store.resolve('ADAUSDT',m)
    r=store.db.execute('SELECT features,outcome FROM samples').fetchone()
    assert json.loads(r[0])=={'x':None};assert r[1]==labels(m,np.array([300]),np.array([100]),np.array([1]))[0]

def test_split_shared_time_and_embargo():
    t=np.repeat(np.arange(2000)*300,2);a,b,c=split(t)
    assert t[a].max()+1800<t[b].min();assert t[b].max()+1800<t[c].min()
    assert not np.any(a&b|a&c|b&c)

def test_deterministic_training_and_holdout_does_not_change_model():
    rng=np.random.default_rng(4);x=rng.normal(size=(1600,3));y=np.tile([0,1,2],534)[:1600];t=np.arange(1600)*300
    first=train(x,y,t,['f_a','f_b','f_c'],['TEST']);_,_,audit=split(t)
    changed=x.copy();changed[audit]*=5
    second=train(changed,y,t,['f_a','f_b','f_c'],['TEST'])
    np.testing.assert_array_equal(probabilities(first,x[:20]),probabilities(second,x[:20]))
    with pytest.raises(ValueError,match='Future'):train(x,y,t,['o_future','f_b','f_c'],['TEST'])

@pytest.mark.parametrize('side,exit_price',[('LONG',103),('SHORT',97)])
def test_paper_both_directions_accounting(store,side,exit_price):
    p=Paper(store,Settings(fee=.0005,slippage=0,initial_atr=1,reward_r=2));now=200000
    assert p.open('TEST',side,100,100,1,now,{})
    opened=p.positions['TEST'].copy();trade=p.tick('TEST',exit_price,exit_price,now+2)
    assert trade['reason']=='TARGET';assert trade['pnl']==pytest.approx((3-(100+exit_price)*.0005)*opened['qty'])
    assert not p.positions

def test_stop_gap_and_restore_explicit(store):
    # Without exchange candles a restart gap stays explicit: the next quote marks it GAPPED.
    p=Paper(store,Settings(slippage=0));p.open('TEST','LONG',100,100,1,200000,{})
    p=Paper(store,Settings(slippage=0));assert p.positions['TEST']['restart_gap']
    trade=p.tick('TEST',95,95,200050)
    assert trade['exit']==95 and trade['quality']=='GAPPED' and trade['reason']=='STOP'
    assert trade['gap_reason']=='Restart: unsampled path unknown' and 'restart_gap' not in trade

def test_quote_gap_replayed_on_minute_candles(store):
    p=Paper(store,Settings(slippage=0,initial_atr=1,reward_r=2));p.open('TEST','LONG',100,100,1,200040,{})
    # Candles cover the gap without touching stop 99 or target 102: position stays observed.
    assert p.replay_gap('TEST',[(200040,100,101,99.5,100.5),(200100,100.5,101,100,100.8)],200150)=={}
    assert p.positions['TEST']['quality']=='OBSERVED_QUOTES' and p.positions['TEST']['last_quote']==200150
    # Candle opening below the stop fills at its open, not at the stale stop price.
    trade=p.replay_gap('TEST',[(200100,100.5,101,100,100.8),(200160,98,98.5,97,98)],200200)
    assert trade['reason']=='STOP' and trade['exit']==98 and trade['gap_fill']=='KLINES_1M'

def test_quote_gap_replay_conservative_and_incomplete(store):
    p=Paper(store,Settings(slippage=0,initial_atr=1,reward_r=2));p.open('TEST','LONG',100,100,1,200040,{})
    assert p.replay_gap('TEST',[(200100,100,101,99.5,100)],200150) is None  # first minute missing
    assert p.replay_gap('TEST',[(200040,100,103,98,100)],200090)['reason']=='STOP'  # stop and target in one candle

def test_trailing_never_loosens_and_pause_manages_open(store):
    p=Paper(store,Settings(slippage=0,reward_r=4));p.open('TEST','LONG',100,100,1,200000,{})
    p.tick('TEST',103,103,200002,atr=.5);stop=p.positions['TEST']['stop'];assert stop==102
    p.tick('TEST',102.5,102.5,200004,atr=5);assert p.positions['TEST']['stop']==stop
    p.enabled=False;assert not p.open('OTHER','SHORT',100,100,1,200005,{})
    assert p.tick('TEST',101,101,200006)['reason']=='STOP'

def test_spread_capital_and_daily_loss(store):
    p=Paper(store,Settings(capital=5,slippage=0,paper_daily_loss_enabled=True))
    assert not p.open('BAD','LONG',100,101,1,200000,{})
    assert p.open('TEST','LONG',100,100,1,200000,{})
    assert p.positions['TEST']['qty']*100<=5
    assert not p.open('OTHER','LONG',100,100,1,200000,{})
    p.tick('TEST',1,1,200002)
    p.config.daily_loss=1
    assert not p.open('OTHER','LONG',100,100,1,200003,{})

def test_book_partial_never_complete_imbalance():
    shallow={'bids':[['99.99','1']],'asks':[['100.01','2']]}
    metrics=book_metrics(shallow)
    assert metrics['windows']['0.005']['imbalance'] is None
    deep={'bids':[['99.99','1'],['99','1']],'asks':[['100.01','2'],['101','2']]}
    assert book_metrics(deep)['windows']['0.005']['quality']=='SNAPSHOT'
    with pytest.raises(ValueError):book_metrics({'bids':[['101','1']],'asks':[['100','1']]})

def test_flow_dedup_gap_and_liquidation_side(store):
    f=Feeds(store);now=f.now()
    assert f.flow_status('TEST')['cvd'] is None
    d=dict(e='aggTrade',s='TEST',a=1,q='2',p='100',m=False,T=now*1000)
    f.message(d);f.message(d);assert f.flow['TEST']['cvd']==2
    f.message({**d,'a':3,'m':True});assert f.flow['TEST']['cvd']==0 and f.flow['TEST']['quality']=='GAPPED'
    f.message(dict(e='forceOrder',o=dict(s='TEST',S='SELL',T=now*1000,ap='100',z='2')))
    assert f.liquidation_status('TEST')['events'][0]['liquidated_side']=='LONG'

def test_nan_stays_missing():assert clean({'oi':float('nan'),'cvd':None})=={'oi':None,'cvd':None}

def test_retraining_split_uses_new_live_time():
    old=np.arange(1000)*300;live=np.arange(1000,2000)*300;t=np.r_[old,live]
    a,b,c=split(t,(live[600],live[800]))
    assert a[1000:1500].all() and not a[1600:].any()
    assert t[a].max()+1800<t[b].min() and t[b].max()+1800<t[c].min()

def test_persisted_cvd_keeps_gap_and_dedup(store):
    store.set('flow',{'TEST':dict(last=10,cvd=15,quality='OBSERVATION_ONLY',started=1,seen=1)})
    f=Feeds(store);f.message(dict(e='aggTrade',s='TEST',a=10,q='2',p='100',m=False,T=f.now()*1000))
    assert f.flow['TEST']['cvd']==15 and f.flow['TEST']['quality']=='GAPPED'

def test_local_api_rejects_cross_origin_mutations(store,monkeypatch):
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from backend.multi_market import service as module
    fake=SimpleNamespace(paper=Paper(store,Settings()),store=store)
    monkeypatch.setattr(module,'service',fake)
    client=TestClient(module.app)
    assert client.post('/api/paper/false').status_code==403
    assert client.post('/api/paper/false',headers={'origin':'https://evil.example'}).status_code==403
    assert client.post('/api/paper/false',headers={'origin':'http://127.0.0.1:8780'}).status_code==200
    assert not fake.paper.enabled
    assert client.get('/',headers={'host':'evil.example'}).status_code==400

def test_causal_features_closed_htf():
    from backend.ada_bot.evolution.features import build
    n=4320;m=np.zeros((n,8));m[:,0]=np.arange(n)*60
    close=100+np.sin(np.arange(n)/37);m[:,1]=close;m[:,2]=close+.2;m[:,3]=close-.2;m[:,4]=close;m[:,5]=20;m[:,6]=5;m[:,7]=10
    t,x,names,_=build(m);changed=m.copy();changed[3600:,1:5]*=2
    t2,x2,_,_=build(changed)
    np.testing.assert_allclose(x[t<=3600*60],x2[t2<=3600*60],equal_nan=True)
    t3,x3,_,_=build(m[:3617])
    np.testing.assert_allclose(x3[-1],x[np.flatnonzero(t==t3[-1])[0]],equal_nan=True)
    assert len(names)==243 and not any(n.startswith('o_') for n in names)

def test_slow_count_serves_cached_rows_and_refreshes_in_background(tmp_path):
    import time as clock
    from backend.multi_market.store import Store,SlowCount
    s=Store(tmp_path/'s.sqlite');s.event('A',{})
    c=SlowCount(s,'SELECT count(*) FROM events',every=.05)
    assert c.get()==(1,)
    s.event('B',{})
    assert c.get()==(1,)  # the status call never recounts on the caller's thread
    for _ in range(100):
        if c.get()==(2,):break
        clock.sleep(.02)
    assert c.get()==(2,)
