import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from .modeling import estimator,folds,fit,predict,evaluate,PROTOCOL
from ..opportunity_analysis.analysis import guard


def test_feature_guard():
    with pytest.raises(ValueError):guard(['f_rsi','o_60m_long_label'])


def test_time_folds_and_calibration_purge():
    times=np.arange(2000)*300
    for train,test in folds(times):assert times[train[-1]]+7200<times[test[0]]
    x=np.column_stack([np.sin(np.arange(2000)),np.cos(np.arange(2000))]);y=(x[:,0]>0).astype(int)
    with threadpool_limits(limits=1):bundle,_=fit(x,y,times,['f_a','f_b'],'Logistic')
    assert bundle['info']['train_last']+7200<bundle['info']['calibration_first']


@pytest.mark.parametrize('kind,config',[('Logistic',{'C':.1}),('Boosting',{'max_leaf_nodes':15})])
def test_deterministic_training_and_missing(kind,config):
    rng=np.random.default_rng(100301);x=rng.normal(size=(1000,3));y=(x[:,0]+rng.normal(size=1000)>.1).astype(int);x[::17,2]=np.nan
    before=x.copy()
    with threadpool_limits(limits=1):
        a=estimator(kind,config).fit(x,y);b=estimator(kind,config).fit(x,y)
        assert np.array_equal(a.predict_proba(x),b.predict_proba(x))
    assert np.array_equal(x,before,equal_nan=True)


def test_fixed_buckets_top_counts_and_empty_high_confidence():
    y=np.tile([0,1],500);p=np.linspace(.1,.5,1000);times=np.arange(1000)*300
    result=evaluate(y,p,times,.5)
    assert result['probability_ge_70']['n']==0 and result['probability_ge_70']['actual_good_rate'] is None
    assert [result['top'][str(k)]['n'] for k in (10,5,2,1)]==[100,50,20,10]
    assert sum(x['n'] for x in result['deciles'])==1000
    assert not result['top']['1']['reliable_sample_size']


def test_validation_not_training_input():
    import inspect
    from . import __main__ as entry
    assert list(inspect.signature(fit).parameters)==['x','y','times','names','kind']
    source=inspect.getsource(entry.main)
    assert source.index("write('model_freeze.json'")<source.index('validation=frame.filter')
    assert PROTOCOL['fixed_high_confidence']==.7
