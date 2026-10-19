import numpy as np
from backend.ada_bot.sequence_learning.diagnostics import split,describe,groups,shifted


def test_internal_split_stays_within_original_training_and_purges():
    t=np.arange(10000)*300.;y=np.ones((10000,3,3))
    fit,val=split(t,y)
    assert t[fit[-1]]+21600<=t[val[0]]
    assert t[val[-1]]+21600<=t[6000]
    changed=y.copy();changed[6000:]=np.nan
    ff,vv=split(t,changed)
    np.testing.assert_array_equal(fit,ff);np.testing.assert_array_equal(val,vv)


def test_constant_probabilities_identified_and_bad_confidence_penalized():
    y=np.ones((10,3,3));y[::2,:,0]=-1
    r=np.zeros_like(y)
    result=describe(y,r,np.full((10,3),.5),np.full(3,.5))
    assert result[0]['probability_std']==0 and result[0]['brier']==.25
    wrong=np.where(y[:,:,0]>0,.01,.99)
    bad=describe(y,r,wrong,np.full(3,.5))
    assert bad[0]['brier']>.9 and bad[0]['extreme_fraction']==1
    assert sum(b['count'] for b in bad[0]['buckets'])==10


def test_group_partition_and_shift_preserve_masks_and_other_features():
    names=['f_5m_rsi','f_1h_confirmed_low_distance_atr','f_5m_rvol_3','f_5m_ema20_distance_atr','f_5m_atr_fraction','f_5m_body_atr']
    g=groups(names);assert sorted(j for v in g.values() for j in v)==list(range(len(names)))
    x=np.arange(120,dtype=np.float32).reshape(10,12);before=x.copy()
    out=shifted(x,[2],2,8,3)
    np.testing.assert_array_equal(x,before)
    np.testing.assert_array_equal(out[2:8,2],np.roll(x[2:8,2],3))
    np.testing.assert_array_equal(out[2:8,8],np.roll(x[2:8,8],3))
    np.testing.assert_array_equal(out[:,1],x[:,1])
