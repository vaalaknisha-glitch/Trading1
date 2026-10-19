import copy
import json
import pytest
from backend.market.models import utc_datetime
from ..dynamic.fixtures import candles,definitions
from ..dynamic_search.evaluate import Runner
from ..dynamic_search.space import genome_hash
from ..evaluator import metrics
from .core import load_candidates,HASHES,PERIODS,ordered,flags,compact,combined,SOURCE

def test_exact_hashes():
    assert {n:genome_hash(s) for n,s in load_candidates().items()}==HASHES

def test_tampering_rejected(tmp_path):
    for f in ('candidate_details.json','shortlist.json'): (tmp_path/f).write_bytes((SOURCE/f).read_bytes())
    data=json.loads((tmp_path/'candidate_details.json').read_text()); data[0]['strategy']['direction']='LONG'
    (tmp_path/'candidate_details.json').write_text(json.dumps(data))
    with pytest.raises(ValueError): load_candidates(tmp_path)

def test_evaluation_immutable():
    data,a,b=candles(); s=definitions()[0]; before=s.model_dump_json(); Runner(data).evaluate(s,a,b)
    assert s.model_dump_json()==before

def test_boundaries():
    dates=[tuple(map(utc_datetime,PERIODS[p])) for p in (5,6,7)]
    assert [(b-a).days for a,b in dates]==[90,60,60]
    assert dates[0][1]==dates[1][0] and dates[1][1]==dates[2][0]
    assert dates[0][0].isoformat()=='2026-02-24T00:20:00+00:00'
    assert dates[-1][1].isoformat()=='2026-09-22T00:20:00+00:00'

def test_original_range_unchanged():
    m=json.loads((SOURCE/'manifest.json').read_text())
    assert m['coverage']['start']=='2025-08-28T00:20:00+00:00'
    assert m['coverage']['end']=='2026-02-24T00:20:00+00:00'

def test_ordering():
    assert [r['period'] for r in ordered([{'period':i} for i in range(7,0,-1)])]==list(range(1,8))
    with pytest.raises(ValueError): ordered([{'period':i} for i in range(1,7)])

def test_combined_drawdown():
    data,a,b=candles(); s=definitions()[0]; one=compact(Runner(data).evaluate(s,a,b),s,1); rows=[]
    for i,v in enumerate([2,-1,1,-3,1,-2,1],1):
        r=copy.deepcopy(one); r['period']=i
        for name,flows in r['closed_flows'].items():
            flows[0]['net_R']=v; flows[0]['exit_at']=f'2026-01-{i:02d}T01:00:00+00:00'
            r['summary']['scenarios'][name]['net_expectancy_R']=v
        rows.append(r)
    m=combined(rows)['MAKER_STRESS']['chronological']
    assert m['max_drawdown_R']==4 and m['net_total_R']==-1

def test_flags_boundary():
    result=flags([.1]*5+[-.15,-.1],[.1]*6+[-.1])
    assert result['MAKER_POSITIVE_5_OF_7'] and not result['MAKER_POSITIVE_6_OF_7']
    assert result['TAKER_POSITIVE_6_OF_7'] and not result['NO_LARGE_FAILURE']
    assert flags([.1]*7,[.1]*7)['NO_LARGE_FAILURE']

def test_exit_aggregation():
    data,a,b=candles(); s=definitions()[2]; r=compact(Runner(data).evaluate(s,a,b),s,5)
    assert r['summary']['exit_counts']['atr_trailing']==1
    assert r['summary']['exit_counts']['partial']==1
    assert r['summary']['exit_counts']['initial_stop']==0

def test_no_external_access(monkeypatch):
    import socket,sqlite3
    def forbidden(*args,**kwargs): raise AssertionError('External access')
    monkeypatch.setattr(socket,'socket',forbidden); monkeypatch.setattr(sqlite3,'connect',forbidden)
    data,a,b=candles(); s=definitions()[0]; compact(Runner(data).evaluate(s,a,b),s,5)
