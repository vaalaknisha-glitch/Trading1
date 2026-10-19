import copy
import numpy as np
import pytest
from tests.test_strategy_evolution import data_fixture, genome
from backend.ada_bot.rolling_audit.simulator import evaluate
from backend.ada_bot.evolution.simulator import evaluate as old_evaluate


def test_target_open_gap_executes_before_later_low_and_discretionary_exit():
    data, names = data_fixture(20); g = genome()
    g.update(stop_atr=1., target_kind='R', target_value=1.)
    # Target about 1.0103 is already executable at minute 10 opening.
    data['minutes'][10, 1:5] = [1.03, 1.04, .97, 1.]
    _, old = old_evaluate(data, names, g, 0, 20, True)
    _, new = evaluate(data, names, g, 0, 20, True)
    assert old[0]['reason'] == 'STOP_AMBIGUOUS'
    assert new[0]['reason'] == 'TARGET_GAP' and new[0]['net_return'] > 0
    assert new[0]['exit_time'] == data['minutes'][10, 0]


def test_no_target_lookahead_when_both_touched_inside_bar():
    data, names=data_fixture(20);g=genome();g.update(stop_atr=1.,target_kind='R',target_value=1.)
    data['minutes'][10, 2:4]=[1.03,.97]
    _, trades=evaluate(data,names,g,0,20,True)
    assert trades[0]['reason']=='STOP_AMBIGUOUS' and trades[0]['net_return']<0
    assert trades[0]['exit_time']==data['minutes'][10,0]+20


def test_high_peak_is_in_drawdown_path():
    data,names=data_fixture(20);g=genome();g['stop_atr']=20
    data['minutes'][1,2]=1.1
    a=evaluate(data,names,g,0,20)
    b=old_evaluate(data,names,g,0,20)
    assert a['mark_drawdown_pct']>9.9 and b['mark_drawdown_pct']<.2


def test_boundary_flat_accounting_and_exact_fee_oracle():
    data,names=data_fixture(20);g=genome()
    r,t=evaluate(data,names,g,0,20,True,force_flat=True)
    buy=1.0001*1.0002;sell=.9999*.9998
    expected=sell/buy-1-.0005*(1+sell/buy)
    assert t[0]['net_return']==pytest.approx(expected)
    assert r['marked_net_pct']==pytest.approx(expected*100)
    assert t[0]['reason']=='WINDOW_END' and r['open_position'] is None
    assert r['equity_path'][-1][1]==pytest.approx(expected)


def test_prefix_execution_unchanged_by_future_features_and_prices():
    data,names=data_fixture(40);g=genome()
    a=evaluate(data,names,g,0,20,True,force_flat=True)
    future=copy.deepcopy(data)
    future['x'][20:]*=100;future['minutes'][100:,1:5]*=5
    b=evaluate(future,names,g,0,20,True,force_flat=True)
    assert a==b


def test_mfe_includes_known_target_fill():
    data,names=data_fixture(20);g=genome();g.update(stop_atr=1.,target_kind='R',target_value=1.)
    data['minutes'][0,2]=1.03
    _,t=evaluate(data,names,g,0,20,True)
    assert t[0]['reason']=='TARGET' and t[0]['mfe']>0


def test_rolling_windows_and_cut_never_include_forward_rows():
    from backend.ada_bot.rolling_audit.runner import windows,cut
    day=86400;start=1759190400
    w=windows(start,start+365*day)
    assert len(w)==9
    assert all(v['search_end']==v['forward_start'] and v['search_end']-v['search_start']==90*day for v in w)
    assert all(a['forward_end']==b['forward_start'] for a,b in zip(w,w[1:]))
    data,_=data_fixture(2000)
    boundary=data['times'][1000]
    part,first=cut(data,data['times'][100],boundary)
    assert part['times'][first]==data['times'][100]
    assert part['times'].max()<boundary and part['minutes'][:,0].max()<boundary


def test_each_search_is_fresh_and_future_changes_cannot_change_selection(tmp_path,monkeypatch):
    from backend.ada_bot.rolling_audit import runner as r
    from backend.ada_bot.night_search import read
    data,names=data_fixture(2000);start=data['times'][0];end=data['times'][1000]
    w=dict(index=0,search_start=start,search_end=end,forward_start=end,forward_end=data['times'][-1])
    monkeypatch.setitem(r.PROTOCOL,'evaluated_candidates_per_window',3)
    monkeypatch.setattr(r,'status',lambda *a,**k:None)
    parent_lengths=[]
    real_propose=r.propose
    def proposal(index,levels,parents):
        parent_lengths.append(len(parents))
        return real_propose(index,levels,parents)
    monkeypatch.setattr(r,'propose',proposal)
    result=dict(closed_trades=25,marked_net_pct=1.,net_bps_per_closed_trade=4.,mark_drawdown_pct=1.,mean_hold_hours=2.)
    def execute(training,*args,**kwargs):
        assert training['minutes'][:,0].max()<end and training['times'].max()<end
        return result
    monkeypatch.setattr(r,'evaluate',execute)
    first=tmp_path/'a';first.mkdir();second=tmp_path/'b';second.mkdir()
    assert r.search_window(first,w,data,names)
    other=copy.deepcopy(data);other['x'][1000:]*=100;other['minutes'][5000:,1:5]*=100
    assert r.search_window(second,w,other,names)
    a=read(first/'selection.json');b=read(second/'selection.json')
    assert a['selected']==b['selected'] and a['threshold_sha256']==b['threshold_sha256']
    assert parent_lengths[0]==parent_lengths[3]==0
    monkeypatch.setattr(r,'evaluate',lambda *a,**k:pytest.fail('completed search recalculated'))
    assert r.search_window(first,w,data,names)


def test_no_policy_is_explicit_and_forward_summary_excludes_search(tmp_path):
    from backend.ada_bot.rolling_audit import runner as r
    from backend.ada_bot.night_search import write,read
    data,names=data_fixture(100)
    w=dict(index=0,search_start=0,search_end=data['times'][0],forward_start=data['times'][0],forward_end=data['minutes'][-1,0]+60)
    folder=tmp_path/'window_00';folder.mkdir()
    write(folder/'selection.json',dict(selected=None))
    r.forward_window(folder,w,data,names)
    summary=r.summarize(tmp_path,1)
    assert summary['complete'] and summary['no_policy_windows']==1 and summary['net_pct_constant_notional']==0
    assert summary['trades']==0 and summary['win_rate'] is None
    f=read(folder/'forward.json');f['phase']='SEARCH';write(folder/'forward.json',f)
    with pytest.raises(ValueError,match='NON_FORWARD'):r.summarize(tmp_path,1)
