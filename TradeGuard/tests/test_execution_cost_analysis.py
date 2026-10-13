import copy
import hashlib
import math
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts.execution_cost_analysis import cost,scenario,break_even,distribution,load_frozen,analyze


def trade(direction='LONG',exit=110,risk=5):
    side=1 if direction=='LONG' else -1
    return dict(id='fixture',direction=direction,actual_virtual_entry=100.,exit_price=float(exit),
        stop_price=100-side*risk,risk_per_unit=float(risk),pnl_r=side*(exit-100)/risk,
        exit_reason='TP1' if side*(exit-100)>0 else 'STOP',mfe=2.,mae=.4)


def test_zero_cost_exact_gross():
    t=trade();t['pnl_r']=1.234567890123
    assert cost(t,0,0)['net_R']==t['pnl_r']
    assert cost(t,0,0)['total_cost_R']==0


@pytest.mark.parametrize('direction,exit',[('LONG',110),('LONG',95),('SHORT',90),('SHORT',105)])
def test_adverse_slippage_decreases_tp_and_stop_results(direction,exit):
    t=trade(direction,exit);r=cost(t,0,10)
    assert r['net_R']<t['pnl_r']
    assert r['slippage_cost_price_units']>0
    side=1 if direction=='LONG' else -1
    assert side*(r['adjusted_entry']-100)>0
    assert side*(r['adjusted_exit']-exit)<0


def test_long_adjustment_and_fee_on_adjusted_notional():
    r=cost(trade(),8,10)
    assert r['adjusted_entry']==pytest.approx(100.05)
    assert r['adjusted_exit']==pytest.approx(109.945)
    assert r['fee_cost_price_units']==pytest.approx(.083998)
    assert r['net_R']==pytest.approx(1.9622004)


def test_short_adjustment():
    r=cost(trade('SHORT',90),8,10)
    assert r['adjusted_entry']==pytest.approx(99.95)
    assert r['adjusted_exit']==pytest.approx(90.045)
    assert r['net_R']==pytest.approx(1.9658004)


def test_fee_R_uses_original_risk_and_tight_stop_amplifies():
    a=cost(trade(risk=5),8,4);b=cost(trade(risk=2),8,4)
    assert a['fee_cost_R']==a['fee_cost_price_units']/5
    assert b['total_cost_R']==pytest.approx(a['total_cost_R']*2.5)
    assert a['total_cost_price_units']==b['total_cost_price_units']


def test_matrix_arithmetic_and_gross_winner_flips():
    rows=[trade(exit=100.01),trade(exit=95)]
    s=scenario(rows,20,15);values=[cost(t,20,15)['net_R'] for t in rows]
    assert s['trades']==2 and s['net_total_R']==sum(values)
    assert s['net_expectancy_R']==sum(values)/2
    assert s['net_win_rate']==0 and s['net_profit_factor']==0
    assert s['gross_winners_to_net_negative']==1


def test_break_even_deterministic_geometry_based():
    rows=[trade(exit=105)]
    a=break_even(rows,1);b=break_even(rows,1)
    assert a==b
    assert a['round_trip_bps']==pytest.approx(20000*5/205)
    assert a['average_cost_R']==pytest.approx(1)
    assert abs(a['net_expectancy_R'])<1e-12
    assert break_even(rows,0)['round_trip_bps']==pytest.approx(a['round_trip_bps'])


def test_no_mutation_or_changed_excursions():
    t=trade();original=copy.deepcopy(t)
    for f in (0,4,20):
        for s in (0,2,15):cost(t,f,s)
    assert t==original
    assert distribution([1,2,3,4])==dict(count=4,p25=1.75,median=2.5,p75=3.25)


@pytest.mark.parametrize('f,s',[(-1,0),(0,-1),(float('nan'),0),(0,20000)])
def test_invalid_scenarios_rejected(f,s):
    with pytest.raises(ValueError):cost(trade(),f,s)


def test_frozen_199_records_and_baseline_untouched_no_replay_or_services():
    def forbidden(*args,**kwargs):raise AssertionError('No strategy/live side effects allowed')
    with patch('backend.shadow.replay.engine.Replay.run',forbidden),patch('backend.market.rest.BybitRESTClient.request',forbidden),patch('backend.shadow.recorder.ShadowRecorder.__init__',forbidden):
        manifest,hashes,periods=load_frozen()
        originals=copy.deepcopy(periods)
        result=analyze(periods,fees=(0,8),slippages=(0,4))
    assert len(periods['combined'])==199
    assert result['gross']['combined']['net_total_R']==pytest.approx(6.925483476424587,abs=1e-10)
    assert result['gross']['period1']['trades']==106 and result['gross']['period2']['trades']==93
    assert periods==originals
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    assert manifest['profile']=='HISTORICAL_CORE_V1'
    for row in result['trade_geometry']:
        original=next(t for t in periods[row['period']] if t['id']==row['id'])
        assert (row['original_MFE_R'],row['original_MAE_R'])==(original['mfe'],original['mae'])
