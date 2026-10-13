import numpy as np
import torch
from scipy.special import expit
from backend.ada_bot.sequence_learning.regularized import splits,calibrate_fit,calibrate,RegularizedTCN,paired_ci
from backend.ada_bot.sequence_learning.model import TCN


def test_four_disjoint_chronological_sections_with_maturity_gaps():
    t=np.arange(10000)*300.;y=np.ones((10000,3,3));s=splits(t,y)
    keys=['fit','validation','calibration','confirmation','final']
    for left,right in zip(keys,keys[1:]):assert t[s[left][-1]]+21600<=t[s[right][0]]
    assert t[s['final'][-1]]+21600<=t[-1]
    yy=y.copy();yy[8000:]=np.nan;other=splits(t,yy)
    for k in keys[:-1]:np.testing.assert_array_equal(s[k],other[k])


def test_zero_dropout_is_original_model_and_eval_deterministic():
    torch.manual_seed(3);base=TCN(4);model=RegularizedTCN(4,0.);model.load_state_dict(base.state_dict())
    x=torch.randn(2,4,48)
    for a,b in zip(base(x),model(x)):torch.testing.assert_close(a,b)
    dropped=RegularizedTCN(4,.2);dropped.eval()
    for a,b in zip(dropped(x),dropped(x)):torch.testing.assert_close(a,b)


def test_calibration_uses_calibration_labels_only_and_preserves_order():
    rng=np.random.default_rng(71);z=rng.normal(size=(2000,3))
    p=expit(4*z);y=np.zeros((2000,3,3));y[:,:,0]=np.where(rng.random((2000,3))<expit(z),1,-1)
    params=calibrate_fit(p[:1000],y[:1000]);q=calibrate(p[1000:],params)
    truth=y[1000:,:,0]>0
    assert ((q-truth)**2).mean()<((p[1000:]-truth)**2).mean()
    for j,(a,b) in enumerate(params):
        assert a>=0
        assert np.all(np.diff(calibrate(np.tile(np.linspace(.01,.99,100)[:,None],(1,3)),params)[:,j])>=0)
    y[1000:]=100
    np.testing.assert_allclose(params,calibrate_fit(p[:1000],y[:1000]))


def test_day_bootstrap_pairing_deterministic_and_zero_for_same_forecast():
    t=np.arange(500)*300.;truth=np.zeros((500,3));p=np.full((500,3),.5)
    a=paired_ci(t,truth,p,np.full(3,.5));b=paired_ci(t,truth,p,np.full(3,.5))
    assert a==b
    assert all(v['delta_brier']==0 and v['interval95']==[0.,0.] for v in a)
