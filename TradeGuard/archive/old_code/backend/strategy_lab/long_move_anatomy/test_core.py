import numpy as np
from .core import RangeTree,Config,outcomes,episode_anchors


def test_first_hit_and_drawdown():
    t=np.arange(1,61)*60;hi=np.full(60,101.);lo=np.full(60,99.);hi[19]=110;lo[9]=96
    r=outcomes([0],[100],t,hi,lo,Config(10,1))[0]
    assert r['o_status']=='REACHED' and r['o_hit_index']==19
    assert abs(r['o_mae_before_hit_percent']-4)<1e-10
    assert abs(r['o_hit_hours']-1/3)<1e-10


def test_incomplete_and_negative():
    t=np.arange(1,61)*60;hi=np.full(60,101.);lo=np.full(60,99.)
    r=outcomes([0,300],[100,100],t,hi,lo,Config(10,1))
    assert [x['o_status'] for x in r]==['NOT_REACHED','INCOMPLETE']


def test_tree_matches_bruteforce():
    values=np.random.default_rng(1).normal(size=70);tree=RangeTree(values)
    for a in range(10):
        for b in range(a+1,70):
            assert tree.query(a,b)==max(values[a:b])
            expected=next((j for j in range(a,b) if values[j]>=.7),-1)
            assert tree.first_at_least(a,b,.7)==expected


def test_episode_groups_and_hindsight_anchor():
    rows=[{'o_status':v} for v in ['REACHED','REACHED','NOT_REACHED','REACHED']]
    assert episode_anchors(rows,[100,90,80,95])==[dict(first=0,last=1,anchor=1),dict(first=3,last=3,anchor=3)]


def test_future_changes_outcomes_not_input_snapshot():
    closes=np.array([100.]);before=closes.copy();t=np.arange(1,61)*60;hi=np.full(60,101.);lo=np.full(60,99.)
    a=outcomes([0],closes,t,hi,lo,Config(10,1));hi[5]=112
    b=outcomes([0],closes,t,hi,lo,Config(10,1))
    assert a[0]['o_status']!=b[0]['o_status'] and np.array_equal(closes,before)
    assert b==outcomes([0],closes,t,hi,lo,Config(10,1))


def test_entry_bar_high_does_not_count_as_future():
    t=np.arange(0,61)*60;hi=np.full(61,101.);hi[0]=200;lo=np.full(61,99.)
    assert outcomes([0],[100],t,hi,lo,Config(10,1))[0]['o_status']=='NOT_REACHED'
