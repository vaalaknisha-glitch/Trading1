import json
import numpy as np
import pytest
from .analysis import guard,split,fit_tree,leaves,auc,univariate,condition_mask,condition_stats,targets


def test_no_outcomes_as_features():
    with pytest.raises(ValueError):guard(['f_5m_rsi','o_60m_long_label'])
    with pytest.raises(ValueError):guard(['timestamp'])
    with pytest.raises(ValueError):condition_mask({'f_x':np.array([1])},[dict(feature='o_future',operator='>',threshold=0)])


def test_chronological_purged_split():
    times=np.arange(1000)*300;d,v,cut=split(times)
    assert cut==times[800] and not np.any(d&v)
    assert (times[d]+120*60<cut).all() and (times[v]>=cut).all()


def test_validation_never_changes_threshold_and_deterministic():
    times=np.arange(6000)*300;d,v,_=split(times)
    x=np.linspace(0,1,len(times)).reshape(-1,1);y=(x[:,0]>.3).astype(float)
    a=fit_tree(x[d],y[d],['f_x'])
    x[v]=-999;y[v]=1-y[v]
    b=fit_tree(x[d],y[d],['f_x'])
    assert json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)
    assert all(len(leaf['path'])<=2 for leaf in leaves(a['tree']))


def test_missing_evidence_remains_missing():
    x=np.array([np.nan,2,3]);before=x.copy();mask=np.isfinite(x)
    stats=univariate(x,np.array([0,1,0]),np.ones(3,dtype=bool))
    assert stats['count']==2 and stats['missing_percent']==pytest.approx(100/3)
    assert np.array_equal(x,before,equal_nan=True) and not mask[0]
    with pytest.raises(ValueError):fit_tree(x[:,None],np.array([0,1,0]),['f_oi'])


def test_auc_ties_and_direction():
    assert auc(np.array([1,2,3,4]),np.array([0,0,1,1]))==1
    assert auc(np.array([1,1,1,1]),np.array([0,0,1,1]))==.5
    assert auc(np.array([4,3,2,1]),np.array([0,0,1,1]))==0


def test_neutral_excluded_not_bad_and_lift():
    y,e=targets(['POSITIVE','NEGATIVE','NEUTRAL','AMBIGUOUS','INCOMPLETE'])
    assert e.tolist()==[True,True,False,False,False]
    s=condition_stats(y,e,np.array([True,False,False,False,False]),np.arange(5)*300)
    assert s['good_rate']==1 and s['baseline_good_rate']==.5 and s['lift']==2
    assert not s['adequate_support']
