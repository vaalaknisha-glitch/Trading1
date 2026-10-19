import json
from datetime import timedelta
import pytest
from ..dynamic.fixtures import candles, definitions
from ..dynamic.evaluator import DynamicEvaluator
from ..dynamic.models import StrategyV2
from ..dynamic.providers import ConfirmedLevels
from .space import generate, genome_hash, validate, neighbors, windows, COSTS
from .evaluate import Runner, summarize, reprice, structure_levels
from .research import Checkpoints, prune, pareto, screen_ok
from .prepare import START, END

@pytest.fixture(scope='module')
def sample(): return generate(100,5)

def test_deterministic(sample): assert [genome_hash(s) for s in sample]==[genome_hash(s) for s in generate(100,5)]
def test_unique(sample): assert len({genome_hash(s) for s in sample})==100
def test_policies(sample):
    for s in sample:
        assert validate(s)==s
        assert len(s.entry_conditions)<=4 and s.signal_timeframe=='5m' and s.execution_timeframe=='1m'
def test_no_target_exit():
    d=definitions()[0].model_dump(); d['profit_policy']={'kind':'NO_HARD_TARGET'}
    with pytest.raises(ValueError): validate(StrategyV2.model_validate(d))
def test_one_trailing(sample):
    assert all(s.management_policy.trailing.kind in ('ATR','STRUCTURE','EMA') for s in sample)
    with pytest.raises(ValueError): StrategyV2.model_validate(definitions()[0].model_dump()|{'management_policy':{'trailing':[]}})
def test_partials(sample):
    assert all(len(s.management_policy.partials)<=2 and sum(p.close_fraction for p in s.management_policy.partials)<=1 for s in sample)
def test_windows():
    ws=windows(START,END); assert len(ws)==4
    for w in ws:
        assert w['train_start']<w['train_end']==w['forward_start']<w['forward_end']<=END
        assert w['train_end']-w['train_start']==timedelta(days=60)
def test_no_own_forward_training():
    for w in windows(START,END): assert w['forward_start']>=w['train_end']
@pytest.mark.parametrize('i',range(3))
def test_direct_state_machine_equality(i):
    data,a,b=candles(); s=definitions()[i]
    assert Runner(data,levels=ConfirmedLevels()).evaluate(s,a,b)==DynamicEvaluator(data).evaluate(s,a,b)
def test_prefix_no_leak():
    data,a,b=candles(); end=a+timedelta(minutes=5); s=definitions()[0]
    prefix={tf:[c for c in cs if c.timestamp+timedelta(minutes=int(c.interval))<=end] for tf,cs in data.items()}
    assert Runner(data).evaluate(s,a,end)==Runner(prefix).evaluate(s,a,end)
def test_structure_confirmation():
    data,a,b=candles(); levels=structure_levels(data['5m'])
    for x in levels.levels: assert x.confirmed_at>=x.formed_at+timedelta(minutes=20)
def test_pruning_deterministic(sample):
    result=dict(scenarios={'MAKER_STRESS':dict(trades=5,net_expectancy_R=.1,max_drawdown_R=2)})
    items=[(s,result) for s in sample]
    assert [genome_hash(s) for s,r in prune(items,10)]==[genome_hash(s) for s,r in prune(list(reversed(items)),10)]
    assert screen_ok(result)
def test_resume(tmp_path):
    a,b=START,END; db=Checkpoints(tmp_path/'checkpoint.sqlite','frozen'); assert db.get('h',a,b) is None
    db.put('h',a,b,{'done':True}); db.db.close()
    db=Checkpoints(tmp_path/'checkpoint.sqlite','frozen'); assert db.get('h',a,b)=={'done':True}
    with pytest.raises(ValueError): Checkpoints(tmp_path/'checkpoint.sqlite','changed')
def difference(a,b):
    if isinstance(a,dict): return sum(difference(a[k],b[k]) for k in a)
    if isinstance(a,list): return sum(difference(x,y) for x,y in zip(a,b))
    return int(a!=b)
def test_one_parameter_and_parent_unchanged(sample):
    for s in sample[:20]:
        before=s.model_dump(mode='json')
        for n in neighbors(s): assert difference(before,n.model_dump(mode='json'))==1
        assert before==s.model_dump(mode='json')
def test_costs():
    assert COSTS['MAKER_STRESS'].maker_fee_bps_per_side==3.24
    assert COSTS['MAKER_STRESS'].slippage_bps_per_side==1
    assert COSTS['TAKER_STRESS'].taker_fee_bps_per_side==9
    assert COSTS['TAKER_STRESS'].slippage_bps_per_side==2
    data,a,b=candles()
    for s in definitions():
        p=Runner(data).evaluate(s,a,b)['closed_trades'][0]
        r=reprice(p,s.direction,s.execution_policy)
        assert r['net_R']==pytest.approx(p['realized_net_R'])
        assert r['fees_R']==pytest.approx(p['fees_R'])
def test_pareto():
    a=dict(hash='a',median_forward=1,worst_forward=.1,max_drawdown_R=2,trades=100,neighbor_survival=.5)
    b=a|dict(hash='b',median_forward=.5)
    c=a|dict(hash='c',trades=200,max_drawdown_R=4)
    assert {r['hash'] for r in pareto([a,b,c])}=={'a','c'}
def test_counters():
    data,a,b=candles(); s=definitions()[2]; result=Runner(data).evaluate(s,a,b); report=summarize(result,s)
    assert report['exit_counts']['partial']==1 and report['exit_counts']['atr_trailing']==1
    assert report['exit_counts']['ambiguous_events']>0
    assert report['planned_trades'][0]['estimated_cost_R']['MAKER_STRESS']>0
def test_no_dca(sample):
    for s in sample: assert not any(k in s.model_dump_json().lower() for k in ['martingale','pyramiding','dca','averaging'])
def test_isolation(monkeypatch):
    import socket, sqlite3
    def blocked(*args,**kwargs): raise AssertionError('External mutation/access')
    monkeypatch.setattr(socket,'socket',blocked); monkeypatch.setattr(sqlite3,'connect',blocked)
    data,a,b=candles(); Runner(data).evaluate(definitions()[0],a,b)
