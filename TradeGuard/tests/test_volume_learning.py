import numpy as np
from backend.ada_bot.volume_learning import dataset,aggregate,targets,split,PROTOCOL

def sample(n=5000):
    t=np.arange(n,dtype=float)
    p=.5+.002*np.sin(t/17)+t*.000001
    return np.column_stack([86400+t*60,p,p+.001,p-.001,p+.0001,np.full(n,100.),np.full(n,50.),50+20*np.sin(t/11)])

def test_future_does_not_enter_any_features():
    a=sample();_,t,x,names=dataset(a)
    b=a.copy();b[4000:,1:5]*=1.1;b[4000:,7]=99
    _,tt,xx,nn=dataset(b)
    assert names==nn and all(n.startswith('f_') and not n.startswith('o_') for n in names)
    assert np.array_equal(t,tt)
    np.testing.assert_allclose(x[t<=a[4000,0]],xx[t<=a[4000,0]],equal_nan=True)

def test_htf_only_closed():
    a=sample();_,t,x,names=dataset(a)
    # Change a minute inside an unfinished 1h candle: earlier 5m snapshots keep same 1h context.
    change=4000;hour_start=a[change,0]//3600*3600
    b=a.copy();b[change,7]=99
    _,_,xx,_=dataset(b)
    cols=[i for i,n in enumerate(names) if n.startswith('f_60m_')]
    idx=np.flatnonzero((t>=hour_start)&(t<hour_start+3600))
    np.testing.assert_allclose(x[np.ix_(idx,cols)],xx[np.ix_(idx,cols)],equal_nan=True)

def test_labels_use_next_open_and_exact_horizon():
    a=sample(300);a[:,1:5]=1.;bars=aggregate(a,5)
    y,net,mfe,mae=targets(bars,2)
    assert len(y)==bars.height-24 and np.all(y==0) and np.all(net<0)
    b=a.copy();b[120:125,1:5]=1.1
    yy,nn,_,_=targets(aggregate(b,5),2)
    assert yy[0]==1 and nn[0]>0

def test_splits_are_purged_and_disjoint():
    times=86400+np.arange(10000)*300
    fit,cal,test=split(times)
    assert times[fit[-1]]+PROTOCOL['purge_seconds']<times[cal[0]]
    assert times[cal[-1]]+PROTOCOL['purge_seconds']<times[test[0]]

def test_feature_determinism():
    _,t,x,n=dataset(sample())
    _,tt,xx,nn=dataset(sample())
    assert n==nn and np.array_equal(t,tt)
    np.testing.assert_allclose(x,xx,equal_nan=True)

def test_model_training_deterministic():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(123);x=rng.normal(size=(900,12));y=(x[:,0]+x[:,1]>0).astype(int)
    with threadpool_limits(limits=1):
        a=HistGradientBoostingClassifier(**PROTOCOL['model'],random_state=PROTOCOL['seed']).fit(x,y)
        b=HistGradientBoostingClassifier(**PROTOCOL['model'],random_state=PROTOCOL['seed']).fit(x,y)
        np.testing.assert_array_equal(a.predict_proba(x),b.predict_proba(x))
