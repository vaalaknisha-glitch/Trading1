import copy
import numpy as np
import pytest
from backend.multi_market.config import Settings
from backend.multi_market.store import Store
from backend.multi_market.paper import Paper
from backend.multi_market.experience import new_episode,close_r
from backend.multi_market.dynamic_exit import apply_action,trail
from backend.multi_market.exit_learning import branch,minute_step,state_vector,ExitPolicy

@pytest.mark.parametrize('side,d',[('LONG',1),('SHORT',-1)])
def test_actions_never_widen_stop_and_can_remove_profit_cap(side,d):
    p=new_episode('X',side,100,100,1,0,Settings(fee=0,slippage=0),{})
    apply_action(p,'PROTECT',100+d*2,1);stop=p['stop']
    apply_action(p,'RIDE',100+d*2,1)
    assert d*(p['stop']-stop)>=0 and p['target'] is None
    trail(p,100+d*7,1)
    assert d*(p['stop']-stop)>0

@pytest.mark.parametrize('side,d',[('LONG',1),('SHORT',-1)])
def test_paper_and_history_dynamic_trailing_match(tmp_path,side,d):
    store=Store(tmp_path/'paper.sqlite');c=Settings(fee=.0005,slippage=.0002)
    paper=Paper(store,c);paper.open('X',side,100,100,1,18000,{})
    p=new_episode('X',side,100,100,1,18000,c,{})
    price=100+d
    paper.tick('X',price,price,18300,1,exit_decision={'action':'RIDE'})
    apply_action(p,'RIDE',price,1);trail(p,price,1)
    for t,price in [(18360,100+d*6),(18420,100+d*4)]:
        result=paper.tick('X',price,price,t,1)
        historical=minute_step(p,[t-60,price,price,price,price],1)
        assert result is None and historical is None
        assert paper.positions['X']['stop']==pytest.approx(p['stop'])
    price=100+d*2;t=18480
    result=paper.tick('X',price,price,t,1);historical=minute_step(p,[t-60,price,price,price,price],1)
    assert result['reason']=='STOP'
    assert result['pnl']/result['qty']/p['risk']==pytest.approx(historical[0])
    store.db.close()

def test_hit_target_cannot_be_retroactively_extended(tmp_path):
    store=Store(tmp_path/'p.sqlite');paper=Paper(store,Settings(fee=0,slippage=0))
    paper.open('X','LONG',100,100,1,18000,{})
    trade=paper.tick('X',104,104,18300,1,exit_decision={'action':'RIDE'})
    assert trade['reason']=='TARGET'
    store.db.close()

def test_hit_stop_has_priority_over_learned_close(tmp_path):
    store=Store(tmp_path/'p.sqlite');paper=Paper(store,Settings(fee=0,slippage=0))
    paper.open('X','SHORT',100,100,1,18000,{})
    trade=paper.tick('X',103,103,18300,1,exit_decision={'action':'CLOSE'})
    assert trade['reason']=='STOP'
    store.db.close()

def test_future_changes_only_labels_and_missing_volume_stays_missing():
    c=Settings(max_hold_hours=.1,fee=0,slippage=0)
    p=new_episode('X','LONG',100,100,1,0,c,{})
    names=['f_volume','f_rsi'];f={'f_rsi':50};before=copy.deepcopy(p)
    v=state_vector(f,names,p,100,0,1)
    m=np.zeros((6,8));m[:,0]=np.arange(6)*60;m[:,1:5]=100
    a=branch(p,'RIDE',100,1,m,np.ones(6));m[2:,1:5]=107
    b=branch(p,'RIDE',100,1,m,np.ones(6))
    assert a!=b and p==before
    assert v==state_vector(f,names,p,100,0,1) and v[0] is None
    assert branch(p,'CLOSE',100,1,m,np.ones(6))==close_r(p,100)

def test_conservative_ambiguity_and_incomplete_path():
    p=new_episode('X','LONG',100,100,1,0,Settings(fee=0,slippage=0),{})
    assert minute_step(copy.deepcopy(p),[0,100,106,97,102],1)==(-1,'STOP_AMBIGUOUS')
    with pytest.raises(ValueError,match='Incomplete'):branch(p,'KEEP',100,1,[],[])

def test_rejected_or_gapped_policy_never_changes_orders():
    policy=ExitPolicy();assert policy.decide({}, {},100,0,1) is None
    policy.bundle={'meta':{'active':False}}
    assert policy.decide({}, {},100,0,1) is None
    policy.bundle={'meta':{'active':True}}
    assert policy.decide({}, {'quality':'GAPPED'},100,0,1) is None

def test_dynamic_state_survives_paper_restart(tmp_path):
    store=Store(tmp_path/'p.sqlite');c=Settings(fee=0,slippage=0);paper=Paper(store,c)
    paper.open('X','LONG',100,100,1,18000,{})
    paper.tick('X',101,101,18300,1,exit_decision={'action':'RIDE'})
    restored=Paper(store,c).positions['X']
    assert restored['target'] is None and restored['dynamic_trail_atr']==3 and restored['quality']=='GAPPED'
    store.db.close()

def test_paired_experiment_exact_fills_separate_results_and_no_duplicate(tmp_path):
    from backend.multi_market.exit_comparison import ExitComparison
    store=Store(tmp_path/'main.sqlite');c=Settings(fee=0,slippage=0)
    main=Paper(store,c);main.open('X','LONG',100,100,1,18000,{})
    experiment=ExitComparison(c,tmp_path/'comparison')
    experiment.observe_entry(main.positions['X']);experiment.observe_entry(main.positions['X'])
    assert len(experiment.dynamic.positions)==len(experiment.baseline.positions)==1
    p=next(iter(experiment.dynamic.positions.values()))
    assert (p['entry'],p['qty'])==(main.positions['X']['entry'],main.positions['X']['qty'])
    class Candidate:
        def decide(self,*args,**kw):
            assert kw['research'] is True
            return {'action':'RIDE'}
    for now,price in [(18290,100),(18300,101),(18302,105),(18304,101)]:
        experiment.tick({'symbol':'X','t':18300,'atr':1,'features':{}},price,price,now,Candidate())
    # Initial deliberate quote gap remains explicit and excluded from aggregate comparison.
    stats=experiment.status(18304)
    assert stats['completed_pairs']==1 and stats['gapped_pairs']==1 and stats['usable_pairs']==0
    assert main.store.trades()==[] and 'X' in main.positions
    assert experiment.symbols()==[]
    experiment.close();store.db.close()

def test_paired_experiment_fresh_quotes_records_different_exits(tmp_path):
    from backend.multi_market.exit_comparison import ExitComparison
    store=Store(tmp_path/'main.sqlite');c=Settings(fee=0,slippage=0)
    main=Paper(store,c);main.open('X','LONG',100,100,1,18000,{})
    experiment=ExitComparison(c,tmp_path/'comparison');experiment.observe_entry(main.positions['X'])
    class Candidate:
        def decide(self,*args,**kw):return {'action':'RIDE'}
    for now in range(18010,18301,10):
        experiment.tick({'symbol':'X','t':18300,'atr':1,'features':{}},101,101,now,Candidate())
    experiment.tick({'symbol':'X','t':18300,'atr':1,'features':{}},105,105,18302,Candidate())
    experiment.tick({'symbol':'X','t':18300,'atr':1,'features':{}},101,101,18304,Candidate())
    stats=experiment.status(18304)
    assert stats['usable_pairs']==1 and stats['dynamic_net']<stats['baseline_net']
    assert stats['difference']==pytest.approx(stats['dynamic_net']-stats['baseline_net'])
    experiment.close();store.db.close()
