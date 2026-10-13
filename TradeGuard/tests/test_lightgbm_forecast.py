import copy
import json

import joblib
import numpy as np
import polars as pl
import pytest

from backend.multi_market import lightgbm_forecast as f

T=1_800_000_000.


def bars():
    return np.asarray([[T-60,999,1000,998,999],
        [T,100,102,99,101],[T+60,101,104,100,103]],dtype=float)


def test_labels_entry_open_costs_and_two_sides():
    result=f.outcomes(bars(),T,T-5,2,f.Contract(minutes=2,fee=0,slippage=0))
    assert result[0,0]==1.5
    assert result[1,0]==-1.5
    assert result[0,1]==.5
    assert result[1,1]==2
    paid=f.outcomes(bars(),T,T-5,2,f.Contract(minutes=2))
    assert (paid[:,0]<result[:,0]).all()
    assert (paid[:,1]>result[:,1]).all()


def test_missing_future_is_missing_not_zero():
    assert f.outcomes(bars()[:-1],T,T-5,2,f.Contract(minutes=2)) is None
    broken=bars();broken[-1,0]+=60
    assert f.outcomes(broken,T,T-5,2,f.Contract(minutes=2)) is None
    with pytest.raises(ValueError):f.outcomes(bars(),T,T+1,2,f.Contract(minutes=2))


def test_outcome_path_cannot_enter_features():
    frame=pl.DataFrame({'f_rsi':[40.],'e_oi':[None],'o_future':[5.]})
    original=f.features(frame,['f_rsi','e_oi'])
    changed=frame.with_columns(pl.lit(-999).alias('o_future'))
    np.testing.assert_equal(original,f.features(changed,['f_rsi','e_oi']))
    assert np.isnan(original[0,1])
    with pytest.raises(ValueError):f.features(frame,['o_future'])
    before=f.outcomes(bars(),T,T-5,2,f.Contract(minutes=2))
    future=bars();future[-1,2]=200;future[-1,4]=199
    after=f.outcomes(future,T,T-5,2,f.Contract(minutes=2))
    assert not np.array_equal(before,after)
    np.testing.assert_equal(original,f.features(changed,['f_rsi','e_oi']))


def test_split_purges_overlapping_outcomes_and_groups_coins():
    candles=np.repeat(T+np.arange(100)*300,3)
    available=candles+np.tile([1,20,40],100)
    ends=candles+60+3600
    (fit,select,audit),(a,b)=f.split(candles,available,ends)
    assert ends[fit].max()<available[select].min()
    assert ends[select].max()<available[audit].min()
    for mask in (fit,select,audit):
        assert np.all(mask.reshape(-1,3)==mask.reshape(-1,3)[:,:1])
    assert not (fit&select).any() and not (select&audit).any()


def test_columns_selected_on_training_only():
    x=np.asarray([[1,np.nan,4],[2,np.nan,4],[3,100,5]],dtype=float)
    assert f.usable_columns(x,np.asarray([True,True,False])).tolist()==[0]


def test_cpu_lightgbm_is_deterministic_with_missing_values(monkeypatch):
    monkeypatch.setitem(f.MODEL_CONFIG,'n_estimators',5)
    monkeypatch.setitem(f.MODEL_CONFIG,'min_child_samples',5)
    rng=np.random.default_rng(34);x=rng.normal(size=(120,4));x[::3,1]=np.nan
    y=x[:,0]*.5+rng.normal(size=120)*.1;t=np.arange(120)
    a=f.train_head(x,y,t,2,'LGBM','net_atr')
    b=f.train_head(x,y,t,2,'LGBM','net_atr')
    np.testing.assert_array_equal(a.predict(x),b.predict(x))
    assert np.isnan(x[0,1])


def test_selection_does_not_read_audit_labels_and_resume_is_frozen(tmp_path,monkeypatch):
    monkeypatch.setitem(f.MODEL_CONFIG,'n_estimators',3)
    monkeypatch.setitem(f.REFERENCE_CONFIG,'max_iter',3)
    n=1500;rng=np.random.default_rng(45);x=rng.normal(size=(n,3))
    x[:700,2]=np.nan
    candles=T+np.arange(n)*300
    net=x[:,0]+rng.normal(size=n)*.1
    y=np.stack([np.column_stack([net,np.abs(net)]),np.column_stack([-net,np.abs(net)])],axis=1)
    data=dict(x=x,y=y,candles=candles,available=candles+10,ends=candles+3660)
    manifest=dict(names=['f_a','f_b','e_oi'],core_names=['f_a','f_b'],threads=2,contract=f.asdict(f.Contract()))
    a=tmp_path/'a';a.mkdir();b=tmp_path/'b';b.mkdir()
    first=f.fit_and_select(a,data,manifest)
    changed=copy.deepcopy(data);audit=f.split(candles,data['available'],data['ends'])[0][2]
    changed['y'][audit]=999999
    second=f.fit_and_select(b,changed,manifest)
    assert first['chosen']==second['chosen']
    for key in first['models']:
        assert first['models'][key]['selection']==second['models'][key]['selection']
        assert first['models'][key]['sha256']==second['models'][key]['sha256']
    assert f.fit_and_select(a,changed,manifest)==first
    model=a/(next(iter(first['models']))+'.joblib');model.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Frozen model'):f.fit_and_select(a,data,manifest)


def test_inference_rejects_stale_and_future():
    bundle=dict(side='LONG')
    assert f.predict_snapshot(bundle,{}, {},available_at=T,now=T+91)['status']=='STALE_OR_FUTURE'
    assert f.predict_snapshot(bundle,{}, {},available_at=T+1,now=T)['status']=='STALE_OR_FUTURE'


def test_risk_and_quantile_metric_semantics():
    y=np.array([[-2.,3],[2.,1]])
    p=np.array([[0.,2,-1],[0.,2,-1]])
    metrics=f.evaluate(y,p)
    assert metrics['rmse']==2
    assert metrics['risk_mae']==1
    assert metrics['p10_observed_fraction']==.5
    assert metrics['positive_forecast_actual_net_atr'] is None
