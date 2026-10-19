import numpy as np
from threadpoolctl import threadpool_limits
from backend.ada_bot.sequence_learning.opportunity_compare import booster_fit, frozen_winners, group_sensitivity
from backend.ada_bot.sequence_learning.data import fit_scaler, transform


def test_boosting_deterministic_native_missing_and_internal_epoch_selection():
    rng=np.random.default_rng(71)
    x=rng.normal(size=(400,4));truth=x[:,0]+x[:,1]>.2;x[::7,2]=np.nan
    original=x.copy()
    config=dict(learning_rate=.1,max_leaf_nodes=5,min_samples_leaf=10,
                l2_regularization=1.,early_stopping=False,warm_start=True)
    models=[];records=[]
    with threadpool_limits(limits=2):
        for _ in range(2):
            model,record=booster_fit(x[:250],truth[:250],x[250:320],truth[250:320],config,[3,6],91)
            models.append(model.predict_proba(x[320:])[:,1]);records.append(record)
    np.testing.assert_array_equal(models[0],models[1])
    assert records[0]==records[1]
    best=min(records[0]['curve'],key=lambda r:r['validation_brier'])
    assert best['iterations']==records[0]['selected_iterations']
    np.testing.assert_array_equal(x,original)
    assert np.isnan(x[::7,2]).all()


def test_later_labels_and_features_do_not_affect_fitted_model_or_selection():
    rng=np.random.default_rng(8);x=rng.normal(size=(300,3));y=x[:,0]>0
    config=dict(max_leaf_nodes=3,min_samples_leaf=10,early_stopping=False,warm_start=True)
    with threadpool_limits(limits=2):
        a,sa=booster_fit(x[:180],y[:180],x[180:230],y[180:230],config,[2,4],4)
        probe=a.predict_proba(x[:50])
        x[230:]=1e8;y[230:]=~y[230:]
        b,sb=booster_fit(x[:180],y[:180],x[180:230],y[180:230],config,[2,4],4)
        np.testing.assert_array_equal(probe,b.predict_proba(x[:50]))
    assert sa==sb


def test_winner_uses_only_internal_brier_and_stable_ties():
    values={'logistic':[{'validation_brier':.2},{'validation_brier':.3},{'validation_brier':.4}],
            'boosting':[{'validation_brier':.3},{'validation_brier':.2},{'validation_brier':.4}]}
    assert frozen_winners(values,[.4,.4,.1])==['logistic','boosting','TCN']
    assert frozen_winners(values,[.2,.2,.4])==['logistic','boosting','logistic']


def test_linear_missing_mask_and_scaler_ignore_later_data():
    x=np.arange(600,dtype=float).reshape(200,3);x[60,0]=np.nan
    median,scale=fit_scaler(x,np.arange(100))
    before=transform(x,median,scale);x[100:]=1e12
    m,s=fit_scaler(x,np.arange(100))
    np.testing.assert_array_equal(m,median);np.testing.assert_array_equal(s,scale)
    assert before[60,0]==0 and before[60,3]==1


def test_group_diagnostic_changes_only_group_and_is_deterministic():
    class Dummy:
        def predict_proba(self,x):
            p=1/(1+np.exp(-x[:,0]));return np.column_stack([1-p,p])
    rng=np.random.default_rng(2);x=rng.normal(size=(300,2));truth=x[:,0]>0
    original=x.copy();names=['f_5m_rsi','f_5m_rvol_3']
    a=group_sensitivity(Dummy(),x,truth,names,100,[10,30])
    b=group_sensitivity(Dummy(),x,truth,names,100,[10,30])
    assert a==b;np.testing.assert_array_equal(x,original)
    by={r['group']:r for r in a['groups']}
    assert by['momentum']['mean_brier_increase']>0
    assert by['volume']['mean_brier_increase']==0
