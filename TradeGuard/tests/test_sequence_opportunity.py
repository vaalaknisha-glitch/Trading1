import numpy as np
import torch
from backend.ada_bot.sequence_learning.opportunity import labels, CONTRACT, classification_loss, metrics


def sample():
    m=np.zeros((370,8));m[:,0]=np.arange(370)*60
    m[:,1:5]=100
    return m,np.array([0.]),np.array([100.]),np.array([1.])


def test_favorable_first_cost_barrier_and_adverse_first():
    m,t,c,a=sample();m[2,2]=102.1
    y,s,_=labels(m,t,c,a)
    assert (s==2).all()  # +2 ATR without the fixed cost buffer is insufficient.
    m[3,2]=102.2;m[5,3]=98.9
    y,s,first=labels(m,t,c,a)
    assert (s==1).all() and (y[:,:,0]==1).all() and (first==4).all()
    m[1,3]=98.9
    y,s,first=labels(m,t,c,a)
    assert (s==0).all() and (y[:,:,0]==-1).all()


def test_ambiguous_timeout_and_missing_are_distinct():
    m,t,c,a=sample();m[1,2]=103;m[1,3]=98
    assert (labels(m,t,c,a)[1]==3).all()
    m,t,c,a=sample();assert (labels(m,t,c,a)[1]==2).all()
    m=np.delete(m,20,axis=0)
    y,s,_=labels(m,t,c,a)
    assert (s==-1).all() and np.isnan(y).all()


def test_horizon_maturity_and_future_cannot_change_prior_features():
    m,t,c,a=sample();m[90,2]=103
    yy,s,_=labels(m,t,c,a)
    np.testing.assert_array_equal(s,[[2,1,1]])
    c0=c.copy();a0=a.copy();prefix=m[:30].copy()
    m[90,2]=100
    other,ss,_=labels(m,t,c,a)
    assert (ss==2).all()
    np.testing.assert_array_equal(c,c0);np.testing.assert_array_equal(a,a0)
    np.testing.assert_array_equal(m[:30],prefix)
    np.testing.assert_array_equal(yy[:,0],other[:,0])
    assert labels(m[:100],t,c,a)[1].tolist()==[[2,-1,-1]]


def test_label_parameters_configurable_and_deterministic():
    m,t,c,a=sample();m[1,2]=101.5
    contract=dict(CONTRACT,favorable_atr=1.)
    assert (labels(m,t,c,a)[1]==2).all()
    left=labels(m,t,c,a,contract);right=labels(m,t,c,a,contract)
    assert (left[1]==1).all()
    for x,y in zip(left,right):np.testing.assert_array_equal(x,y)


def test_classification_loss_ignores_regression_and_empty_high_confidence():
    y=torch.zeros(5,3,3);y[:,:,0]=-1
    logits=torch.zeros(5,3)
    a=classification_loss(torch.zeros_like(y),logits,y)
    b=classification_loss(torch.ones_like(y)*100,logits,y)
    torch.testing.assert_close(a,b)
    y[0,:,0]=1
    rows=metrics(y.numpy(),np.full((5,3),.2),np.full(3,.2))
    assert all(v['above70']['count']==0 and v['above70']['good_rate'] is None for v in rows)
