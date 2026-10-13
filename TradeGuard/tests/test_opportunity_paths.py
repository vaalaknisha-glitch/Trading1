import numpy as np
import pytest
from backend.ada_bot.sequence_learning.opportunity_paths import paths,subsets,summarize


def test_known_path_excursions_and_event_order():
    m=np.zeros((360,8));m[:,0]=np.arange(360)*60;m[:,1:5]=100
    m[2,2]=103;m[2,3]=99.5;m[10,3]=98;m[29,4]=100.5
    r=paths(m,np.array([0.]),np.array([100.]),np.array([1.]))['30']
    assert r['mfe_pct'][0]==3 and r['mae_pct'][0]==2
    assert r['peak_minute'][0]==3 and r['trough_minute'][0]==11
    assert r['status'][0]==1 and r['target_minute'][0]==3
    assert r['adverse_before_target_atr'][0]==.5
    assert r['terminal_less_cost_pct'][0]==pytest.approx(.36)


def test_adverse_then_target_and_ambiguity():
    m=np.zeros((360,8));m[:,0]=np.arange(360)*60;m[:,1:5]=100
    m[1,3]=98;m[2,2]=103
    r=paths(m,np.array([0.]),np.array([100.]),np.array([1.]))['30']
    assert r['status'][0]==0 and r['target_after_adverse'][0]
    m[1,2]=103
    assert paths(m,np.array([0.]),np.array([100.]),np.array([1.]))['30']['status'][0]==3


def test_future_outside_horizon_and_missing_rejected():
    m=np.zeros((360,8));m[:,0]=np.arange(360)*60;m[:,1:5]=100
    before=paths(m,np.array([0.]),np.array([100.]),np.array([1.]))['30']
    m[90,2]=110
    after=paths(m,np.array([0.]),np.array([100.]),np.array([1.]))['30']
    for key in before:np.testing.assert_array_equal(before[key],after[key])
    with pytest.raises(ValueError,match='INCOMPLETE'):paths(m[:-1],np.array([0.]),np.array([100.]),np.array([1.]))


def test_cutoff_uses_calibration_only_and_spacing_has_no_outcome_input():
    times=np.arange(100)*300;p=np.linspace(0,1,100);cal=np.linspace(0,1,200)
    cut,a=subsets(times,p,cal);other,b=subsets(times,1-p,cal)
    assert cut==other==pytest.approx(.9)
    assert a['ranked_top10'].sum()==10
    for name in ('ranked_top10_spaced30','calibration_cutoff_spaced30'):
        assert np.all(np.diff(times[a[name]])>=1800)
    c,d=subsets(times,p,cal)
    for key in a:np.testing.assert_array_equal(a[key],d[key])
