import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import __main__ as audit
from .stats import ranks, spearman, quantiles, search_order, forward_rank, gap, describe


def rows():
    return [dict(hash=str(i), search_expectancy=float(i), forward_expectancy=float(8-i)) for i in range(9)]


def test_exact_windows_and_source_read_only():
    manifest, db=audit.load_source()
    original=json.loads((audit.SOURCE/'manifest.json').read_text())
    assert manifest['windows']==original['windows'] and len(manifest['windows'])==10
    with pytest.raises(Exception, match='readonly'):
        db.execute('CREATE TABLE forbidden(x)')
    db.close()


def test_candidate_immutable_and_paired_forward(monkeypatch):
    from ..dynamic.fixtures import definitions
    s=definitions()[0]; h=audit.genome_hash(s); calls=[]
    runner=SimpleNamespace(evaluate=lambda obj,a,b:calls.append((obj,a.isoformat(),b.isoformat())) or {})
    monkeypatch.setattr(audit,'pack',lambda raw,obj:{'saved':True})
    row=dict(hash=h,forward_start='2026-01-01T00:00:00+00:00',forward_end='2026-01-31T00:00:00+00:00')
    assert audit.evaluate_forward(runner,s,row)=={'saved':True}
    assert calls[0][1:]==(row['forward_start'],row['forward_end']) and audit.genome_hash(s)==h
    with pytest.raises(AssertionError):audit.evaluate_forward(runner,s,row|dict(hash='wrong'))


def test_no_forward_enters_search_metrics():
    from ..dynamic.fixtures import definitions
    s=definitions()[0]
    m=dict(trades=90,net_expectancy_R=.2,profit_factor_net=1.2,net_total_R=18,max_drawdown_R=4,max_consecutive_losses=3)
    w=dict(index=0,search_start='a',evaluation_search_end='b',forward_start='c',forward_end='d')
    result=dict(scenarios={'MAKER_STRESS':m})
    first=audit.search_row(s,result,w,None)
    result['forward_expectancy']=-999
    assert audit.search_row(s,result,w,None)==first
    assert first['neighbor_survival'] is None


def test_rank_ties_and_within_cycle():
    assert ranks([3,1,1,2])==[4,1.5,1.5,3]
    assert [r['hash'] for r in search_order(rows())]==list('876543210')
    assert search_order([dict(hash='b',search_expectancy=1),dict(hash='a',search_expectancy=1)])[0]['hash']=='a'


@pytest.mark.parametrize('pairs,expected',[([(1,2),(2,4),(3,6)],1), ([(1,3),(2,2),(3,1)],-1), ([(1,1),(1,2)],None), ([(None,1)],None)])
def test_spearman(pairs,expected):
    assert spearman(pairs)['rho']==expected


def test_quantile_grouping():
    q=quantiles(rows(),'search_expectancy')
    assert [r['hash'] for r in q['bottom']]==list('012')
    assert [r['hash'] for r in q['top']]==list('678')
    assert not any(quantiles(rows()[:2],'search_expectancy').values())
    tied=[dict(hash=str(i),search_expectancy=1) for i in range(6)]
    assert len(quantiles(tied,'search_expectancy')['middle'])==6


def test_selected_forward_rank():
    assert forward_rank(rows(),'8')==dict(rank=9,count=9,percentile=0)
    assert forward_rank(rows(),'0')==dict(rank=1,count=9,percentile=100)


def test_topk_search_only():
    a=rows(); before=[r['hash'] for r in search_order(a)[:3]]
    for r in a:r['forward_expectancy']=999*int(r['hash'])
    assert [r['hash'] for r in search_order(a)[:3]]==before


def test_optimism_gap_and_missing():
    assert gap(.5,-.25)==-.75
    assert gap(None,1) is None
    assert describe([None,0,1])==dict(observations=3,valid=2,missing=1,mean=.5,median=.5,positive_rate=.5)


def test_isolation_and_no_search_execution():
    source=Path(audit.__file__).read_text(); tree=ast.parse(source)
    # The only Runner.evaluate call is in the paired forward wrapper.
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    evaluators=[n.name for n in functions if any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='evaluate' for c in ast.walk(n))]
    assert evaluators==['evaluate_forward']
    assert str(audit.OUTPUT)=='data\\strategy_lab\\adaptive\\9f_b' or audit.OUTPUT.as_posix()=='data/strategy_lab/adaptive/9f_b'
    assert 'sqlite3.connect' in source and '?mode=ro' in source
    assert all(x not in source for x in ('backend.account','backend.shadow','backend.journal','requests.','httpx.'))
    assert 'Checkpoints(OUTPUT/' in source
