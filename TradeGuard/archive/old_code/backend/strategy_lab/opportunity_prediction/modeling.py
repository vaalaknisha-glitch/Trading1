import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from ..opportunity_analysis.analysis import guard

CONFIGS={'Logistic':[{'C':.1},{'C':1.}], 'Boosting':[{'max_leaf_nodes':15},{'max_leaf_nodes':31}]}
PROTOCOL=dict(seed=100301,purge_seconds=7200,inner_folds=[[.4,.6],[.6,.8]],calibration_start_fraction=.8,
    configs=CONFIGS,selection='mean chronological fold log loss, lower wins; configuration order breaks ties',
    calibration='fixed sigmoid on held-out final 20% DISCOVERY; final base model uses earlier 80% with purge',
    boosting=dict(max_iter=150,learning_rate=.05,l2_regularization=10,min_samples_leaf=100,early_stopping=False),
    probability_edges=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1],fixed_high_confidence=.7,top_fractions=[.1,.05,.02,.01],
    minimum_reliable_count=500,minimum_reliable_days=7,primary_predictions='sigmoid calibrated',
    extended_missing='complete-case on real OI/flow only; no synthetic zeros',
    target='POSITIVE vs NEGATIVE 60m, conditional on non-neutral resolved outcome',
    threads=1,interpretation='Discovery calibration block only; permutation AUC loss and 2x2 partial dependence, not SHAP or causality')


def estimator(kind,config):
    if kind=='Logistic':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(**config,max_iter=1000,random_state=PROTOCOL['seed']))
    return HistGradientBoostingClassifier(**config,**PROTOCOL['boosting'],random_state=PROTOCOL['seed'])


def folds(times):
    out=[]
    for a,b in PROTOCOL['inner_folds']:
        start=times[int(len(times)*a)];end=times[int(len(times)*b)]
        train=np.flatnonzero(times+PROTOCOL['purge_seconds']<start);test=np.flatnonzero((times>=start)&(times<end))
        assert len(train) and len(test) and times[train].max()+7200<times[test].min()
        out.append((train,test))
    return out


def logits(p):
    p=np.clip(p,1e-7,1-1e-7);return np.log(p/(1-p)).reshape(-1,1)


def fit(x,y,times,names,kind):
    """Receives DISCOVERY arrays only. No validation arguments or access."""
    guard(names);scores=[]
    for config in CONFIGS[kind]:
        values=[]
        for train,test in folds(times):
            model=estimator(kind,config);model.fit(x[train],y[train]);p=model.predict_proba(x[test])[:,1]
            values.append(dict(log_loss=float(log_loss(y[test],p)),auc=float(roc_auc_score(y[test],p)),train_end=int(times[train[-1]]),test_start=int(times[test[0]]),test_end=int(times[test[-1]]),train_count=len(train),test_count=len(test)))
        scores.append(dict(config=config,folds=values,mean_log_loss=float(np.mean([v['log_loss'] for v in values]))))
    selected=min(range(len(scores)),key=lambda i:scores[i]['mean_log_loss'])
    cut=times[int(len(times)*PROTOCOL['calibration_start_fraction'])]
    train=np.flatnonzero(times+7200<cut);cal=np.flatnonzero(times>=cut)
    model=estimator(kind,CONFIGS[kind][selected]);model.fit(x[train],y[train]);raw=model.predict_proba(x[cal])[:,1]
    calibrator=LogisticRegression(C=1.,random_state=PROTOCOL['seed']).fit(logits(raw),y[cal])
    info=dict(kind=kind,features=names,candidates=scores,selected=selected,selected_config=CONFIGS[kind][selected],
        train_count=len(train),calibration_count=len(cal),train_last=int(times[train[-1]]),calibration_first=int(times[cal[0]]),
        discovery_last=int(times[-1]),discovery_baseline=float(y.mean()),calibration_slope=float(calibrator.coef_[0,0]))
    return dict(model=model,calibrator=calibrator,info=info),cal


def predict(bundle,x):
    raw=bundle['model'].predict_proba(x)[:,1]
    return bundle['calibrator'].predict_proba(logits(raw))[:,1],raw


def metrics(y,p):
    return dict(n=len(y),baseline_good=float(y.mean()),mean_prediction=float(p.mean()),roc_auc=float(roc_auc_score(y,p)),
        pr_auc_average_precision=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p)))


def group(y,p,times,index):
    n=len(index);days=len(np.unique(times[index]//86400));base=float(y.mean());rate=float(y[index].mean()) if n else None
    return dict(n=n,days=days,predicted_probability=float(p[index].mean()) if n else None,actual_good_rate=rate,baseline=base,
        lift=rate/base if n else None,reliable_sample_size=n>=500 and days>=7)


def evaluate(y,p,times,discovery_baseline):
    order=np.argsort(p,kind='stable');deciles=[dict(decile=i+1,**group(y,p,times,idx)) for i,idx in enumerate(np.array_split(order,10))]
    edges=PROTOCOL['probability_edges'];bins=[]
    for a,b in zip(edges,edges[1:]):
        idx=np.flatnonzero((p>=a)&((p<b) if b<1 else (p<=b)));bins.append(dict(lower=a,upper=b,**group(y,p,times,idx)))
    top={str(int(f*100)):group(y,p,times,order[-int(np.ceil(len(y)*f)):]) for f in PROTOCOL['top_fractions']}
    ece=sum(r['n']*abs(r['predicted_probability']-r['actual_good_rate']) for r in bins if r['n'])/len(y)
    return dict(**metrics(y,p),discovery_constant_brier=float(brier_score_loss(y,np.full(len(y),discovery_baseline))),
        validation_prevalence_constant_brier=float(y.mean()*(1-y.mean())),ece_10_fixed_bins=ece,deciles=deciles,probability_bins=bins,top=top,
        probability_ge_70=group(y,p,times,np.flatnonzero(p>=.7)))


def interpret(bundle,x,y,names):
    """Only discovery holdout, bounded deterministic subsample."""
    guard(names);idx=np.linspace(0,len(y)-1,min(2000,len(y)),dtype=int);x=x[idx];y=y[idx]
    raw=bundle['model'].predict_proba(x)[:,1];base=roc_auc_score(y,raw);importance=[];rng=np.random.default_rng(PROTOCOL['seed'])
    for j,n in enumerate(names):
        changed=x.copy();changed[:,j]=changed[rng.permutation(len(x)),j]
        score=roc_auc_score(y,bundle['model'].predict_proba(changed)[:,1]);importance.append(dict(feature=n,auc_loss=float(base-score)))
    importance.sort(key=lambda r:(-r['auc_loss'],r['feature']))
    top=[names.index(r['feature']) for r in importance[:3]];reference=x[np.linspace(0,len(x)-1,min(300,len(x)),dtype=int)];effects=[];interactions=[]
    for j in top:
        lo,hi=np.nanquantile(x[:,j],[.25,.75]);rates=[]
        for value in (lo,hi):
            copy=reference.copy();copy[:,j]=value;rates.append(float(predict(bundle,copy)[0].mean()))
        effects.append(dict(feature=names[j],q25=float(lo),q75=float(hi),p_low=rates[0],p_high=rates[1],difference=rates[1]-rates[0]))
    for a in range(len(top)):
        for b in range(a+1,len(top)):
            j,k=top[a],top[b];values=[]
            for v in np.nanquantile(x[:,j],[.25,.75]):
                for w in np.nanquantile(x[:,k],[.25,.75]):
                    copy=reference.copy();copy[:,j]=v;copy[:,k]=w;values.append(float(predict(bundle,copy)[0].mean()))
            interactions.append(dict(features=[names[j],names[k]],p_LL_LH_HL_HH=values,difference_in_differences=values[3]-values[2]-values[1]+values[0]))
    return dict(source='DISCOVERY calibration block; no validation explanation fitting',sample=len(y),importance=importance,partial_dependence=effects,interactions=interactions)
