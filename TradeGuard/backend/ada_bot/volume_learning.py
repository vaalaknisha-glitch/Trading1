"""Automatic offline Binance volume/price-response learning. No order execution.

All closed bars, not just historical winners. Fixed chronological fit/calibration/test.
The target is a positive net fixed-horizon return, NOT profit from a deployed exit policy.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import hashlib
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from threadpoolctl import threadpool_limits
from backend.indicators.common import State

ROOT=Path(__file__).resolve().parents[2]/'data/ada_bot'
PROTOCOL={'version':'BINANCE_VOLUME_LEARN_V1','seed':101001,'horizons_hours':[2,4,6],
    'split':[.6,.2,.2],'purge_seconds':21600,'calibration':'sigmoid on separate chronological 20%',
    'model':dict(max_iter=180,max_leaf_nodes=31,min_samples_leaf=200,learning_rate=.05,l2_regularization=10,early_stopping=False),
    'fees_each_side':.0005,'slippage_each_side':.0002,'spread_assumption':.0002,
    'windows_bars':[3,6,12,24,72,288],'probability_buckets':[[0,.3],[.3,.5],[.5,.6],[.6,.7],[.7,.8],[.8,1.000001]],
    'target':'positive fixed-horizon LONG return after assumed fees/spread/slippage; NO stop or dynamic exit',
    'feature_selection':'all defined causal features; no selection from TEST','live_promotion':False}

def load(cache):
    chunks=[];hasher=hashlib.sha256()
    for path in sorted(cache.glob('*.json')):
        raw=path.read_bytes();hasher.update(raw);rows=json.loads(raw)
        chunks.append(np.array([[r[0]/1000,*[float(r[j]) for j in (1,2,3,4,5,8,9)]] for r in rows],dtype=float))
    if not chunks:raise ValueError('No cached Binance minute data')
    a=np.concatenate(chunks)
    if not np.all(np.diff(a[:,0])==60):raise ValueError('MINUTE_GAP')
    if not np.isfinite(a).all() or np.any(a[:,7]<0) or np.any(a[:,7]>a[:,5]+1e-6):raise ValueError('INVALID_TAKER_DATA')
    return a,hasher.hexdigest()

def aggregate(a,n):
    if a[0,0]%(n*60):raise ValueError('UNALIGNED_DATA')
    b=a[:len(a)//n*n].reshape(-1,n,8)
    return pl.DataFrame({'time':b[:,0,0]+n*60,'open':b[:,0,1],'high':b[:,:,2].max(1),
        'low':b[:,:,3].min(1),'close':b[:,-1,4],'volume':b[:,:,5].sum(1),
        'trades':b[:,:,6].sum(1),'buy':b[:,:,7].sum(1)})

def features(frame,prefix):
    c=pl.col;close=frame['close'].to_numpy();high=frame['high'].to_numpy();low=frame['low'].to_numpy()
    previous=np.r_[close[0],close[:-1]]
    tr=np.maximum(high-low,np.maximum(np.abs(high-previous),np.abs(low-previous)))
    state=State();atr=[state.smooth('atr',float(v),14,wilder=True) for v in tr]
    f=frame.with_columns(pl.Series('atr',atr), (2*c('buy')-c('volume')).alias('delta'))
    safe_volume=pl.when(c('volume')>0).then(c('volume')).otherwise(None)
    safe_range=pl.when(c('high')>c('low')).then(c('high')-c('low')).otherwise(None)
    expressions=[(c('atr')/c('close')).alias('atr_fraction'),
        ((c('close')-c('open'))/c('atr')).alias('body_atr'),
        ((pl.min_horizontal('close','open')-c('low'))/safe_range).alias('lower_wick_fraction'),
        ((c('high')-pl.max_horizontal('close','open'))/safe_range).alias('upper_wick_fraction'),
        ((c('close')-c('low'))/safe_range).alias('close_location'),
        (c('buy')/safe_volume).alias('taker_buy_fraction'),
        (c('delta')/safe_volume).alias('delta_fraction'),
        (c('delta')/safe_volume).diff().alias('delta_fraction_change')]
    for w in PROTOCOL['windows_bars']:
        v=c('volume').rolling_mean(w).shift(1)
        v=pl.when(v>0).then(v).otherwise(None)
        prior_low=c('low').rolling_min(w).shift(1)
        prior_high=c('high').rolling_max(w).shift(1)
        sum_v=c('volume').rolling_sum(w)
        sum_v=pl.when(sum_v>0).then(sum_v).otherwise(None)
        expressions.extend([
            (c('volume')/v).alias(f'rvol_{w}'),
            (c('trades')/pl.when(c('trades').rolling_mean(w).shift(1)>0).then(c('trades').rolling_mean(w).shift(1)).otherwise(None)).alias(f'trade_intensity_{w}'),
            ((c('close')-c('close').shift(w))/c('atr')).alias(f'return_atr_{w}'),
            (c('delta').rolling_sum(w)/sum_v).alias(f'flow_balance_{w}'),
            ((c('close')-prior_low)/c('atr')).alias(f'distance_prior_low_{w}'),
            ((c('close')-prior_high)/c('atr')).alias(f'distance_prior_high_{w}'),
            ((c('low')<prior_low)&(c('close')>prior_low)).cast(pl.Float64).alias(f'sweep_reclaim_{w}'),
            (((c('close')-c('open'))/c('atr'))/(c('volume')/v)).alias(f'price_response_per_rvol_{w}')])
    out=f.select('time',*expressions)
    return out.rename({n:prefix+n for n in out.columns if n!='time'})

def dataset(a):
    bars=aggregate(a,5);f=features(bars,'f_5m_').sort('time')
    for interval in (15,60):
        f=f.join_asof(features(aggregate(a,interval),f'f_{interval}m_').sort('time'),on='time',strategy='backward')
    names=[n for n in f.columns if n.startswith('f_')]
    x=f.select(names).to_numpy();x[~np.isfinite(x)]=np.nan
    return bars,f['time'].to_numpy(),x,names

def targets(bars,hours):
    h=hours*12;n=bars.height-h
    entry=bars['open'].to_numpy()[1:n+1]*(1+PROTOCOL['spread_assumption']/2)*(1+PROTOCOL['slippage_each_side'])
    exit_price=bars['close'].to_numpy()[h:]*(1-PROTOCOL['spread_assumption']/2)*(1-PROTOCOL['slippage_each_side'])
    ratio=exit_price/entry
    net=ratio-1-PROTOCOL['fees_each_side']*(1+ratio)
    hi=np.lib.stride_tricks.sliding_window_view(bars['high'].to_numpy()[1:],h).max(1)
    lo=np.lib.stride_tricks.sliding_window_view(bars['low'].to_numpy()[1:],h).min(1)
    return (net>0).astype(int),net,hi/entry-1,np.maximum(0,1-lo/entry)

def split(times):
    first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    return (np.flatnonzero(times+21600<first),np.flatnonzero((times>=first)&(times+21600<second)),np.flatnonzero(times>=second))

def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p)).reshape(-1,1)

def buckets(y,p,mae):
    out=[]
    for low,high in PROTOCOL['probability_buckets']:
        mask=(p>=low)&(p<high);n=int(mask.sum())
        out.append({'range':[low,min(high,1)],'n':n,'mean_probability':float(p[mask].mean()) if n else None,
            'actual_positive_net_rate':float(y[mask].mean()) if n else None,
            'mae_p90_price_percent':float(np.quantile(mae[mask],.9)*100) if n else None})
    return out

def run(root=ROOT):
    started=time.monotonic();output=root/'volume_learning'/str(time.time_ns());output.mkdir(parents=True)
    (output/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2))
    print('Loading existing Binance cache; no private keys',flush=True)
    a,source_hash=load(root/'binance_backtests/cache');bars,times,x,names=dataset(a)
    # Use the same year as the prior replay, retaining the earlier three days only as warmup.
    keep=(times>=a[0,0]+3*86400)&(times<=a[-1,0]+60-21600)
    sample=np.flatnonzero(keep);t=times[sample];fit,cal,test=split(t);xx=x[sample]
    def stamp(v):return datetime.fromtimestamp(float(v),timezone.utc).isoformat()
    manifest={'source_sha256':source_hash,'features':names,'feature_count':len(names),
        'ranges':{label:[stamp(t[idx[0]]),stamp(t[idx[-1]])] for label,idx in [('fit',fit),('calibration',cal),('test',test)]},
        'unavailable':['historical order book / true book OFI','liquidations','OI'],
        'caveat':'taker imbalance is not order-book imbalance; absorption features are proxies, not proven passive replenishment'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    bundles={};outcomes={};diagnostics={}
    with threadpool_limits(limits=1):
        for hours in PROTOCOL['horizons_hours']:
            y,net,mfe,mae=targets(bars,hours);y,net,mfe,mae=[v[sample] for v in (y,net,mfe,mae)]
            if len(np.unique(y[fit]))<2 or len(np.unique(y[cal]))<2:raise ValueError('ONE_CLASS_TRAINING')
            print(f'Training {hours}h on earlier data; TEST untouched',flush=True)
            model=HistGradientBoostingClassifier(**PROTOCOL['model'],random_state=PROTOCOL['seed']).fit(xx[fit],y[fit])
            calibrator=LogisticRegression(C=1,random_state=PROTOCOL['seed']).fit(logit(model.predict_proba(xx[cal])[:,1]),y[cal])
            bundle={'model':model,'calibrator':calibrator,'features':names,'protocol':PROTOCOL}
            joblib.dump(bundle,output/f'model_{hours}h.joblib');bundles[hours]=bundle;outcomes[hours]=(y,net,mfe,mae)
            diagnostics[hours]={}
            for label,mask in [('recovered',y[fit]==1),('did_not_recover',y[fit]==0)]:
                values=mae[fit][mask]
                diagnostics[hours][label]={'n':len(values),'drawdown_price_percent_p50_p75_p90_p95':(np.quantile(values,[.5,.75,.9,.95])*100).tolist()}
        freeze={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('model_*.joblib')}
        (output/'freeze.json').write_text(json.dumps(freeze,indent=2))
        # Interpret on calibration data only; no feature selection or retuning follows.
        chosen=bundles[4];indices=cal[np.linspace(0,len(cal)-1,min(1200,len(cal)),dtype=int)]
        reference=xx[indices].copy();yy=outcomes[4][0][indices]
        def calibrated(v):return chosen['calibrator'].predict_proba(logit(chosen['model'].predict_proba(v)[:,1]))[:,1]
        base=roc_auc_score(yy,calibrated(reference));rng=np.random.default_rng(PROTOCOL['seed']);importance=[]
        for j,name in enumerate(names):
            permuted=reference.copy();permuted[:,j]=permuted[rng.permutation(len(permuted)),j]
            importance.append({'feature':name,'calibration_auc_drop':float(base-roc_auc_score(yy,calibrated(permuted)))})
        importance.sort(key=lambda v:v['calibration_auc_drop'],reverse=True)
        results={}
        for hours,bundle in bundles.items():
            y,net,mfe,mae=outcomes[hours]
            probability=bundle['calibrator'].predict_proba(logit(bundle['model'].predict_proba(xx[test])[:,1]))[:,1]
            results[hours]={'test_n':len(test),'baseline':float(y[test].mean()),
                'auc':float(roc_auc_score(y[test],probability)),
                'pr_auc':float(average_precision_score(y[test],probability)),
                'brier':float(brier_score_loss(y[test],probability)),
                'buckets':buckets(y[test],probability,mae[test]),'fit_only_drawdown_diagnostics':diagnostics[hours]}
    report={'manifest':manifest,'results':results,'importance_4h_calibration_only':importance,'runtime_seconds':time.monotonic()-started,
        'status':'RESEARCH_MODELS_NOT_DEPLOYED',
        'limitations':['Not a trading backtest: overlapping examples, fixed-time labels, no position simulator.',
            'No stop/TP selection; winner MAE alone must not be used to choose a stop.',
            'Funding and real spread unavailable; costs assumed, not reconstructed.',
            'This historical period was already used for other research; it is not pristine research holdout.',
            'No claim of a profitable scalping strategy or calibrated probabilities on future live data.']}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'volume_learning/latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(output),'feature_count':len(names),'results':results,'runtime_seconds':report['runtime_seconds']}),flush=True)
    return report

if __name__=='__main__':
    argparse.ArgumentParser(description='Train offline volume-response models; never place orders').parse_args();run()
