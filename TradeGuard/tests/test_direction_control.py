import numpy as np
from backend.ada_bot.sequence_learning.direction_control import activity_edges,activity_bins,cutoff_from_past,matched,CONTRACT
from backend.ada_bot.sequence_learning.opportunity import labels


def test_symmetric_targets_mirrored_neutral_and_ambiguity():
    m=np.zeros((360,8));m[:,0]=np.arange(360)*60;m[:,1:5]=100
    args=(np.array([0.]),np.array([100.]),np.array([1.]))
    assert labels(m,*args,CONTRACT)[1][0,0]==2
    m[1,2]=101.1;assert labels(m,*args,CONTRACT)[1][0,0]==1
    m[1,2]=100;m[1,3]=98.9;assert labels(m,*args,CONTRACT)[1][0,0]==0
    m[1,2]=101.1;assert labels(m,*args,CONTRACT)[1][0,0]==3


def test_activity_bins_fitted_on_past_and_explicit_missing():
    x=np.arange(600,dtype=float).reshape(300,2);fit=np.arange(100)
    a=activity_edges(x,fit);x[100:]=1e9
    assert a==activity_edges(x,fit)
    x[0]=np.nan
    assert activity_bins(x,a)[0]==9
    assert np.all(activity_bins(x[1:],a)<9)


def test_cutoff_uses_past_predictions_only_and_rejects_negative_direction():
    p=np.array([[.7,.1,.2],[.6,.2,.2]])
    assert cutoff_from_past(p)==0
    p=np.array([[.1,.7,.2],[.2,.6,.2]])
    assert np.isclose(cutoff_from_past(p),.58)


def test_activity_matching_removes_composition_effect_and_is_deterministic():
    # Two strata with up rates 80% and 20%; selection changes mix, not within-stratum rate.
    y=[];selected=[];bins=[]
    for b,count_selected in ((0,40),(1,10)):
        rate=.8 if b==0 else .2
        for choose,n in ((True,count_selected),(False,50-count_selected)):
            y.extend([1]*int(n*rate)+[0]*(n-int(n*rate)));selected.extend([choose]*n);bins.extend([b]*n)
    y=np.array(y);selected=np.array(selected);bins=np.array(bins);times=np.arange(100)*86400
    result=matched(times,y,selected,bins,20)
    assert y[selected].mean()>y[~selected].mean()
    assert abs(result['excess'])<1e-12
    assert result==matched(times,y,selected,bins,20)


def test_multiclass_training_deterministic_and_ignores_future():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(19);x=rng.normal(size=(240,4));x[::7,3]=np.nan
    y=np.where(x[:,0]>.3,1,np.where(x[:,0]<-.3,0,2))
    with threadpool_limits(limits=2):
        first=HistGradientBoostingClassifier(max_iter=4,max_leaf_nodes=4,early_stopping=False,random_state=19)
        first.fit(x[:160],y[:160]);p=first.predict_proba(x[:30])
        x[160:]=1e7;y[160:]=2
        second=HistGradientBoostingClassifier(max_iter=4,max_leaf_nodes=4,early_stopping=False,random_state=19)
        second.fit(x[:160],y[:160])
        np.testing.assert_array_equal(p,second.predict_proba(x[:30]))
        assert second.classes_.tolist()==[0,1,2]
