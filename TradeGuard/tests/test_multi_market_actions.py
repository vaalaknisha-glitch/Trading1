import numpy as np
import pytest
from backend.multi_market.config import Settings
from backend.multi_market.store import Store
from backend.multi_market.experience import new_episode,vector,advance,close_r,Experience,explore
from backend.multi_market.action_learning import history_episode,partitions,fit_head
from backend.multi_market.paper import Paper

@pytest.fixture
def store(tmp_path):
    s=Store(tmp_path/'test.sqlite');yield s;s.db.close()

@pytest.mark.parametrize('side,price',[('LONG',104),('SHORT',96)])
def test_counterfactual_matches_paper_costs_and_guards(store,side,price):
    c=Settings(slippage=.0002);now=18000;paper=Paper(store,c)
    assert paper.open('X',side,100,100,1,now,{})
    real=paper.positions['X'].copy();p=new_episode('X',side,100,100,1,now,c,{})
    # Cross target, including fees and adverse slippage, in both engines.
    price=105 if side=='LONG' else 95
    r=advance(p,price,now+2,1);trade=paper.tick('X',price,price,now+2)
    assert trade['reason']==r['reason']=='TARGET'
    assert trade['pnl']/(real['qty']*p['risk'])==pytest.approx(r['reward'])

def fixture():
    minutes=np.zeros((31,8));minutes[:,0]=np.arange(31)*60;minutes[:,1:5]=100
    times=np.arange(300,1801,300,dtype=float);x=np.column_stack([np.full(len(times),.01),np.arange(len(times))])
    return minutes,times,x,['f_5m_atr_fraction','f_test']

def test_future_changes_reward_not_entry_state():
    m,t,x,n=fixture();c=Settings(max_hold_hours=.1,fee=0,slippage=0)
    a=history_episode(m,t,x,n,0,'LONG',c)
    changed=m.copy();changed[6:,1:5]=99
    b=history_episode(changed,t,x,n,0,'LONG',c)
    np.testing.assert_array_equal(a['entry'],b['entry']);assert a['reward']!=b['reward']
    x2=x.copy();x2[2:,1]=999
    z=history_episode(m,t,x2,n,0,'LONG',c)
    np.testing.assert_array_equal(a['entry'],z['entry'])

def test_ohlc_ambiguity_is_stop_first_and_gap_rejected():
    m,t,x,n=fixture();c=Settings(max_hold_hours=.1,fee=0,slippage=0)
    m[5,2]=105;m[5,3]=97
    r=history_episode(m,t,x,n,0,'LONG',c)
    assert r['reason']=='STOP_AMBIGUOUS' and r['reward']==pytest.approx(-1)
    assert history_episode(np.delete(m,6,0),t,x,n,0,'LONG',c) is None

def test_observe_both_sides_before_decision_and_label_only_at_close(store):
    c=Settings(fee=0,slippage=0);e=Experience(store,['f_x'],c)
    s=dict(symbol='X',t=18000,atr=1,features={'f_x':None});e.observe(s,100,100,18001)
    assert len(e.pending)==2
    assert store.db.execute('SELECT count(*) FROM policy_states WHERE target_r IS NOT NULL').fetchone()[0]==0
    e.tick(s,105,105,18003)
    assert e.status()['usable']==2
    rows=store.db.execute('SELECT target_r FROM policy_states').fetchall()
    assert len(rows)==2 and sorted(r[0] for r in rows)==[-2.5,2.5]

def test_restart_or_quote_gap_excluded_from_learning(store):
    c=Settings();e=Experience(store,['f_x'],c);s=dict(symbol='X',t=18000,atr=1,features={'f_x':3})
    e.observe(s,100,100,18001);e=Experience(store,['f_x'],c);e.tick(s,105,105,18005)
    assert e.status()['usable']==0 and e.status()['gapped']==2
    assert store.db.execute('SELECT count(*) FROM policy_states WHERE target_r IS NOT NULL').fetchone()[0]==0

def test_purged_episode_split_keeps_overlapping_rewards_out():
    opened=np.array([1,3,5,7,9]);ends=np.array([2,4,9,10,11]);fit,audit=partitions(opened,ends,7)
    assert fit.tolist()==[True,True,False,False,False]
    assert audit.tolist()==[False,False,False,True,True]

def test_action_training_deterministic_and_audit_does_not_fit():
    rng=np.random.default_rng(8);x=rng.normal(size=(800,4));y=x[:,0]+rng.normal(size=800)*.1
    opened=np.arange(800)*300;ends=opened+600;cut=opened[550]
    a,ma=fit_head(x,y,opened,ends,cut)
    altered=y.copy();altered[550:]=-y[550:]
    b,mb=fit_head(x,altered,opened,ends,cut)
    np.testing.assert_array_equal(a.predict(x[:30]),b.predict(x[:30]))
    assert ma['max_training_outcome_time']<ma['first_audit_episode']
    assert ma['passed'] and not mb['passed']

def test_constant_and_missing_features_use_train_only_mask():
    x=np.column_stack([np.arange(800)%17,np.zeros(800),np.full(800,np.nan)]).astype(float)
    y=x[:,0];opened=np.arange(800)*300;ends=opened+600
    x[550:,1]=5 # future variation must not make the column eligible
    model,report=fit_head(x,y,opened,ends,opened[550])
    assert model.columns==[0] and report['used_features']==1

def test_learned_close_cannot_override_hard_stop(store):
    p=Paper(store,Settings());p.open('X','LONG',100,100,1,18000,{})
    assert p.tick('X',95,95,18400,learned_close=True)['reason']=='STOP'

def test_learned_exit_and_deterministic_exploration(store):
    p=Paper(store,Settings());p.open('X','LONG',100,100,1,18000,{})
    assert p.tick('X',100,100,18301,learned_close=True)['reason']=='LEARNED_EXIT'
    assert explore('X',18000,.2)==explore('X',18000,.2)
    assert explore('X',18000,1) and not explore('X',18000,0)
    assert Settings().entry_probability==.45

@pytest.mark.parametrize('threshold,learned,expected',[(.45,False,'LONG'),(.6,False,None),(.45,True,'SHORT')])
def test_execution_uses_lower_threshold_or_learned_action(store,monkeypatch,threshold,learned,expected):
    import asyncio
    from types import SimpleNamespace
    from backend.multi_market.service import Service
    class StopLoop(Exception):pass
    async def end_loop(*args):raise StopLoop()
    monkeypatch.setattr(asyncio,'sleep',end_loop)
    service=Service.__new__(Service);service.store=store
    service.settings=Settings(entry_probability=threshold,exploration_fraction=0)
    service.paper=Paper(store,service.settings);service.experience=Experience(store,['f_x'],service.settings)
    service.policy=SimpleNamespace(bundle=None,predict=lambda head,f,p,*args:(.2 if p['d']==1 else .5) if learned else None)
    service.feed=SimpleNamespace(now=lambda:18001,quotes={'X':dict(bid=100,ask=100,t=18001,received=18001)})
    service.markets={'X':dict(symbol='X',t=18000,price=100,atr=1,features={'f_x':1},feature_missing=0,entry_pending=True,
        prediction=dict(long=.46,short=.44,neutral=.1))}
    with pytest.raises(StopLoop):asyncio.run(service.execution())
    assert (service.paper.positions.get('X') or {}).get('side')==expected
    assert service.experience.status()['total']==2 # skipped decisions also have counterfactuals

@pytest.mark.parametrize('atr,earlier,reason,pnl,expected',[(1,0,'STOP',-1,'LONG'),(5,0,'STOP',-1,None),(1,5,'STOP',-1,None),
    (1,4,'STOP',-1,'LONG'),(1,6,'STOP',.5,'LONG'),(1,6,'TARGET',2,'LONG')])
def test_execution_skips_wide_stop_and_coin_after_losing_stops(store,monkeypatch,atr,earlier,reason,pnl,expected):
    import asyncio,json
    from types import SimpleNamespace
    from backend.multi_market.service import Service
    class StopLoop(Exception):pass
    async def end_loop(*args):raise StopLoop()
    monkeypatch.setattr(asyncio,'sleep',end_loop)
    for i in range(earlier):  # trades on this coin within the last 24 h
        with store.db:store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',('X',90000-i*3600,90001-i*3600,json.dumps(dict(pnl=pnl,reason=reason,stop=98,initial_stop=98))))
    service=Service.__new__(Service);service.store=store
    service.settings=Settings(entry_probability=.45,exploration_fraction=0)  # 2 ATR stop: 2 % or 10 % of price
    service.paper=Paper(store,service.settings);service.experience=None
    service.policy=SimpleNamespace(bundle=None,predict=lambda *args:None)
    service.feed=SimpleNamespace(now=lambda:100001,quotes={'X':dict(bid=100,ask=100,t=100001,received=100001)})
    service.markets={'X':dict(symbol='X',t=100000,price=100,atr=atr,features={'f_x':1},feature_missing=0,entry_pending=True,
        prediction=dict(long=.46,short=.44,neutral=.1))}
    with pytest.raises(StopLoop):asyncio.run(service.execution())
    assert (service.paper.positions.get('X') or {}).get('side')==expected

def test_paper_saves_price_only_ticks_at_most_every_10s(store,monkeypatch):
    import time
    p=Paper(store,Settings());p.open('X','LONG',100,100,1,18000,{})
    saved=[];monkeypatch.setattr(store,'set',lambda k,v:saved.append(k))
    p.tick('X',100.1,100.1,18001);assert saved==[]
    p.saved_at-=11;p.tick('X',100.2,100.2,18002);assert saved==['positions']
    assert p.tick('X',97,97,18003)['reason']=='STOP' and saved[-1]=='positions'

def test_real_exit_uses_same_pinned_model_as_paper(store,monkeypatch,tmp_path):
    import asyncio,json,time
    from types import SimpleNamespace
    from backend.multi_market.service import Service
    from backend.multi_market.paper_exit_router import PaperExitRouter
    class StopLoop(Exception):pass
    async def end_loop(*args):raise StopLoop()
    monkeypatch.setattr(asyncio,'sleep',end_loop)
    root=tmp_path/'paper_exit';root.mkdir()
    (root/'control.json').write_text(json.dumps(dict(enabled=True)),encoding='utf8')
    (root/'activation.json').write_text(json.dumps(dict(version='a'*64)),encoding='utf8')
    router=PaperExitRouter(SimpleNamespace(bundle=None),Settings(),root)
    seen=[];saved=[]
    async def tick(s,q,now,policy):seen.append(policy)
    class Lock:
        async def __aenter__(self):pass
        async def __aexit__(self,*a):pass
    position=dict(symbol='X')
    service=Service.__new__(Service);service.store=store;service.paper_exit_policy=router;service.exit_policy='LEGACY_FAILED_AUDIT'
    service.live=SimpleNamespace(client=object(),last_sync=time.time(),lock=Lock(),state=dict(position=position),tick=tick,
        save=lambda:saved.append(1),real_signals=None,net_failures=0,armed=False)
    service.real_signals=asyncio.Queue();service.markets={'X':{}};service.feed=SimpleNamespace(quotes={'X':dict(bid=1)},now=lambda:1)
    service.markets['X']={'t':0}
    with pytest.raises(StopLoop):asyncio.run(service.real_execution())
    assert seen==[router] and position['exit_policy_version']=='a'*64 and position['exit_policy_mode']=='SEQUENTIAL_PAPER' and saved
