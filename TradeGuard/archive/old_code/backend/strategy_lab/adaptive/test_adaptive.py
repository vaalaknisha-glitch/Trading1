from datetime import datetime,timedelta,timezone
import pytest
from ..dynamic_search.space import generate,genome_hash
from ..dynamic_search.research import Checkpoints
from ..dynamic_search.evaluate import Runner
from ..dynamic.fixtures import candles,definitions
from ..evaluator import metrics
from .protocol import windows,choose,forward_equity,drift,PROTOCOL
from .data import History

START=datetime(2025,8,28,0,20,tzinfo=timezone.utc)

def candidate(h='a',ex=.1,dd=4,trades=100,neighbor=(.1,.2)):
    return dict(hash=h,result={'scenarios':{'MAKER_STRESS':dict(trades=trades,net_expectancy_R=ex,profit_factor_net=1.5,max_drawdown_R=dd)}},neighbor_expectancies=list(neighbor))

def trade(value,at):
    return dict(net_R=value,gross_R=value,fees_R=0,slippage_R=0,duration_seconds=60,exit_reason='STOP',exit_at=at)

def forward(i,values):
    start=START+timedelta(days=30*i); end=start+timedelta(days=30)
    flows=[trade(v,(start+timedelta(minutes=j+1)).isoformat()) for j,v in enumerate(values)]
    return dict(phase='FORWARD',start=start.isoformat(),end=end.isoformat(),flows={n:flows for n in ['GROSS','MAKER_STRESS','TAKER_STRESS']})

def test_chronology():
    ws=windows(START,START+timedelta(days=390)); assert len(ws)==10
    for w in ws:
        assert w['search_start']<w['search_end']==w['forward_start']<w['forward_end']
        assert w['evaluation_search_end']<w['forward_start']

def test_physical_search_cutoff():
    h=History(); w=windows(h.start,h.end)[0]
    data=h.slice(w['search_start'],w['search_end'],strict=True)
    assert all(c.timestamp+timedelta(minutes=int(c.interval))<w['forward_start'] for cs in data.values() for c in cs)

def test_selection_has_no_forward_input():
    a=candidate(); before=choose([a]); a['future_forward_profit']=100000
    assert choose([a])[0]['hash']==before[0]['hash']

def test_seeds():
    ws=windows(START,START+timedelta(days=390))
    assert [w['seed'] for w in ws]==list(range(PROTOCOL['base_seed'],PROTOCOL['base_seed']+10))
    assert [genome_hash(s) for s in generate(5,ws[0]['seed'])]==[genome_hash(s) for s in generate(5,ws[0]['seed'])]

def test_deterministic_selection():
    a,b=candidate('a'),candidate('b',ex=.2)
    assert choose([a,b])[0]['hash']==choose([b,a])[0]['hash']=='b'

def test_no_policy():
    assert choose([candidate(ex=-.1)])[0] is None
    m=forward_equity([forward(0,[])])['MAKER_STRESS']
    assert m['trades']==0 and m['net_total_R']==0 and m['net_expectancy_R'] is None

def test_genome_immutable_forward():
    data,a,b=candles(); s=definitions()[0]; before=s.model_dump_json(); Runner(data).evaluate(s,a,b)
    assert s.model_dump_json()==before

def test_next_cycle_uses_completed_history():
    a,b=windows(START,START+timedelta(days=150))[:2]
    assert b['search_start']<=a['forward_start'] and b['search_end']==a['forward_end']

def test_neighbor_requirements_and_lexicographic():
    assert choose([candidate(neighbor=(-.1,.2))])[0] is not None
    assert choose([candidate(neighbor=(-.1,-.2,.1))])[0] is None
    assert choose([candidate(neighbor=(None,.2))])[0] is None
    assert choose([candidate(dd=30.1)])[0] is None
    assert choose([candidate(trades=59)])[0] is None
    assert choose([candidate('a',ex=2,neighbor=(.1,.2)),candidate('b',ex=.1,neighbor=(.2,.2))])[0]['hash']=='b'

def test_hash_tie_break(): assert choose([candidate('z'),candidate('a')])[0]['hash']=='a'

def test_only_forward_equity():
    r=forward(0,[1]); r['phase']='SEARCH'
    with pytest.raises(ValueError): forward_equity([r])

def test_no_duplicate_forward_overlap():
    with pytest.raises(ValueError): forward_equity([forward(0,[1]),forward(0,[1])])
    assert forward_equity([forward(0,[1]),forward(1,[-1])])['MAKER_STRESS']['trades']==2

def test_chronological_dd():
    records=[forward(1,[-3,1,-2,1]),forward(0,[2,-1,1])]
    m=forward_equity(records)['MAKER_STRESS']; assert m['max_drawdown_R']==4 and m['net_total_R']==-1

def test_policy_drift():
    s=definitions()[0]; one=dict(index=0,hash=genome_hash(s),genome=s.model_dump(mode='json'))
    r=drift([one,one|{'index':1},dict(index=2,hash=None,genome=None)])
    assert r['exact_same']==1 and r['entry_same']==1 and r['selection_changes']==1

def test_resume_completed_evaluation(tmp_path):
    path=tmp_path/'checkpoints.sqlite'; c=Checkpoints(path,'fixed'); end=START+timedelta(days=1)
    c.put('a',START,end,{'complete':True}); c.db.close(); restored=Checkpoints(path,'fixed')
    assert restored.get('a',START,end)=={'complete':True}
    assert restored.get('b',START,end) is None
    with pytest.raises(ValueError): Checkpoints(path,'changed')

def test_no_dca():
    assert all(not any(v in s.model_dump_json().lower() for v in ['dca','pyramid','martingale','averaging']) for s in generate(30))

def test_no_live_access(monkeypatch):
    import socket,sqlite3
    def blocked(*a,**kw): raise AssertionError('Live access')
    monkeypatch.setattr(socket,'socket',blocked); monkeypatch.setattr(sqlite3,'connect',blocked)
    data,a,b=candles(); Runner(data).evaluate(definitions()[0],a,b); choose([candidate()])
