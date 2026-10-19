import numpy as np
import torch
from backend.ada_bot.sequence_learning.data import targets,mature_indices,fit_scaler,transform,PROTOCOL
from backend.ada_bot.sequence_learning.model import CausalBlock,Sequences,initialize,predict
from backend.ada_bot.sequence_learning.runner import train,model_hash
from backend.ada_bot.volume_learning import dataset
from tests.test_volume_learning import sample


def test_future_changes_labels_not_available_features():
    a=sample(5000); bars,t,x,names=dataset(a)
    b=a.copy(); b[3500:,1:5]*=1.1
    bb,tt,xx,nn=dataset(b)
    known=t<=a[3500,0]
    np.testing.assert_allclose(x[known],xx[known],equal_nan=True)
    atr=x[:,names.index('f_5m_atr_fraction')]*bars['close'].to_numpy()
    y=targets(a,t,bars['close'].to_numpy(),atr)
    yy=targets(b,t,bb['close'].to_numpy(),atr)
    assert np.any(np.abs(y[known]-yy[known])>1)
    assert all(name.startswith('f_') and not name.startswith('o_') for name in names)


def test_labels_known_example_and_last_incomplete():
    a=sample(600); a[:,1:5]=1.; bars,t,_,_=dataset(a)
    a[60:90,2]=1.2; a[60:90,3]=.9; a[85:90,4]=1.1
    y=targets(a,t,bars['close'].to_numpy(),np.full(len(t),.01))
    np.testing.assert_allclose(y[11,0],[10,20,10],rtol=1e-5)
    assert np.isnan(y[-1]).all()


def test_maturity_purge_and_scaler_ignore_future():
    t=np.arange(1000)*300.; y=np.ones((1000,3,3),dtype=np.float32)
    idx=mature_indices(t,y,t[600])
    assert t[idx[-1]]+21600<=t[600]
    x=np.random.default_rng(2).normal(size=(1000,4)); x[20,0]=np.nan
    m,s=fit_scaler(x,idx); changed=x.copy(); changed[600:]=1e9
    mm,ss=fit_scaler(changed,idx)
    np.testing.assert_array_equal(m,mm); np.testing.assert_array_equal(s,ss)
    v=transform(x,m,s)
    assert v[20,0]==0 and v[20,4]==1


def test_sequence_ends_at_forecast_time():
    x=np.arange(400,dtype=np.float32).reshape(100,4)
    ds=Sequences(x,np.array([60]))
    np.testing.assert_array_equal(ds[0].numpy(),x[13:61].T)


def test_causal_convolution_cannot_read_later_steps():
    torch.manual_seed(1); block=CausalBlock(4,4)
    x=torch.randn(2,4,48); y=x.clone(); y[:,:,25:]=100
    torch.testing.assert_close(block(x)[:,:,:25],block(y)[:,:,:25])


def test_deterministic_learning_resume_and_validation_isolation(tmp_path):
    rng=np.random.default_rng(3)
    x=rng.normal(size=(220,4)).astype(np.float32)
    y=rng.normal(size=(220,3,3)).astype(np.float32); y[:,:,1:]=np.abs(y[:,:,1:])
    indices=np.arange(47,130); hashes=[]
    for i in range(2):
        home=tmp_path/str(i); home.mkdir()
        model=initialize(4); before=model_hash(model)
        xx=x.copy(); yy=y.copy()
        if i==1: xx[150:]=1000; yy[150:]=1000
        train(model,xx,yy,indices,0,1,home,lambda s:None)
        if i==0:
            model=initialize(4) # resume restores both weights and optimizer
        train(model,xx,yy,indices,0,2,home,lambda s:None)
        hashes.append(model_hash(model))
        assert hashes[-1]!=before
    assert hashes[0]==hashes[1]
    a,b=predict(model,x,np.array([150,151])); aa,bb=predict(model,x,np.array([150,151]))
    np.testing.assert_array_equal(a,aa); np.testing.assert_array_equal(b,bb)
    assert (a[:,:,1:]>=0).all()


def test_closed_htf_context():
    a=sample(3000); b=a.copy(); b[2905,5:]*=2
    _,t,x,n=dataset(a); _,_,xx,_=dataset(b)
    cols=[i for i,name in enumerate(n) if name.startswith('f_60m_')]
    mask=t<(a[2905,0]//3600+1)*3600
    np.testing.assert_allclose(x[np.ix_(mask,cols)],xx[np.ix_(mask,cols)],equal_nan=True)
