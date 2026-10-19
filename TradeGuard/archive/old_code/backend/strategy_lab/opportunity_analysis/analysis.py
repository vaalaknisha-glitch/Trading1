from __future__ import annotations
import numpy as np
import polars as pl

EXTENDED=['f_oi','f_oi_change_5m','f_delta_5m','f_cvd_utc_day','f_buy_volume_5m','f_sell_volume_5m','f_trade_count_5m']
PROTOCOL=dict(discovery_fraction=.8,purge_minutes=120,primary_horizon=60,confirmation_horizons=[30,120],
    maximum_depth=2,threshold_quantiles=[.25,.5,.75],minimum_leaf=500,minimum_leaf_fraction=.05,
    minimum_report_days=7,core_discovery_coverage=.95,label_comparison='POSITIVE vs NEGATIVE; neutral excluded from binary comparison but counted',
    selection='Discovery-only Gini reduction; no validation retuning; all leaves retained',missing='No imputation; extended cohort requires all 7 genuine evidence values')


def guard(names):
    if any(not n.startswith('f_') or n.startswith('o_') for n in names):raise ValueError('Only f_ feature columns allowed')


def prepare(frame):
    expressions=[]
    for tf in ('5m','15m','1h'):
        lo=pl.col(f'f_{tf}_donchian_low');hi=pl.col(f'f_{tf}_donchian_high')
        expressions.append(pl.when(hi>lo).then((pl.col(f'f_{tf}_close')-lo)/(hi-lo)).otherwise(None).alias(f'f_{tf}_donchian_position'))
    names=[f'f_{tf}_ema20_above_50' for tf in ('5m','15m','1h')]
    expressions.append(pl.when(pl.all_horizontal([pl.col(n).is_not_null() for n in names])).then(pl.sum_horizontal([pl.col(n).cast(pl.Int8) for n in names])).otherwise(None).alias('f_htf_bullish_alignment_count'))
    return frame.with_columns(expressions)


def split(times):
    cut=times[int(len(times)*PROTOCOL['discovery_fraction'])]
    return (times+PROTOCOL['purge_minutes']*60<cut),times>=cut,int(cut)


def targets(labels):
    labels=np.asarray(labels);eligible=np.isin(labels,['POSITIVE','NEGATIVE'])
    return (labels=='POSITIVE').astype(float),eligible


def average_ranks(x):
    _,inverse,counts=np.unique(x,return_inverse=True,return_counts=True)
    ends=np.cumsum(counts);return (ends-(counts-1)/2)[inverse]


def auc(x,y):
    good=y==1;ng=int(good.sum());nb=len(y)-ng
    if not ng or not nb:return None
    return float((average_ranks(x)[good].sum()-ng*(ng+1)/2)/(ng*nb))


def quantiles(x):
    return [float(v) for v in np.quantile(x,[.1,.25,.5,.75,.9])] if len(x) else None


def univariate(x,y,mask):
    total=int(mask.sum());mask=mask&np.isfinite(x);a=x[mask];b=y[mask];score=auc(a,b)
    return dict(total=total,count=len(a),missing_percent=100*(total-len(a))/total if total else None,
        good_count=int((b==1).sum()),bad_count=int((b==0).sum()),good_q10_q25_median_q75_q90=quantiles(a[b==1]),bad_q10_q25_median_q75_q90=quantiles(a[b==0]),
        auc_higher_is_good=score,rank_biserial=2*score-1 if score is not None else None,
        direction='HIGHER_GOOD' if score is not None and score>.5 else 'LOWER_GOOD' if score is not None and score<.5 else 'NONE')


def tree_features(names):
    """Fixed interpretable pool: omit raw price/size regime proxies from interactions."""
    suffixes=('rsi','rsi_change','macd_hist','macd_hist_change','adx','adx_change','atr_percent','bb_width','volume_spike',
              'ema20_distance_atr','ema50_distance_atr','ema200_distance_atr','ema20_slope','ema50_slope',
              'ema20_above_50','swing_high_higher','swing_low_higher','donchian_position')
    return [n for n in names if n in EXTENDED or n=='f_htf_bullish_alignment_count' or any(n==f'f_{tf}_{s}' for tf in ('5m','15m','1h') for s in suffixes)]


def fit_tree(x,y,names):
    guard(names)
    if not np.isfinite(x).all():raise ValueError('No missing-value imputation allowed')
    minimum=max(PROTOCOL['minimum_leaf'],int(np.ceil(len(y)*PROTOCOL['minimum_leaf_fraction'])))
    thresholds=[np.unique(np.quantile(x[:,j],PROTOCOL['threshold_quantiles'])).tolist() for j in range(len(names))] if len(y) else [[] for n in names]
    def node(indices,path,depth):
        values=y[indices];n=len(indices);rate=float(values.mean()) if n else None
        best=None;parent=n*(rate*(1-rate)) if n else 0
        if depth<PROTOCOL['maximum_depth'] and n>=2*minimum:
            for j,name in enumerate(names):
                for threshold in thresholds[j]:
                    left=x[indices,j]<=threshold;nl=int(left.sum());nr=n-nl
                    if min(nl,nr)<minimum:continue
                    a=float(values[left].mean());b=float(values[~left].mean());gain=parent-nl*a*(1-a)-nr*b*(1-b)
                    if gain>1e-12 and (best is None or gain>best[0]+1e-12):best=(gain,j,float(threshold),left)
        if best is None:return dict(kind='leaf',count=n,good_rate=rate,path=path)
        gain,j,t,left=best
        return dict(kind='split',feature=names[j],threshold=t,gini_gain=gain,
            left=node(indices[left],path+[dict(feature=names[j],operator='<=',threshold=t)],depth+1),
            right=node(indices[~left],path+[dict(feature=names[j],operator='>',threshold=t)],depth+1))
    return dict(features=names,minimum_leaf=minimum,thresholds=dict(zip(names,thresholds)),tree=node(np.arange(len(y)),[],0))


def leaves(node):
    return [node] if node['kind']=='leaf' else leaves(node['left'])+leaves(node['right'])


def condition_mask(columns,path):
    if not path:return np.ones(len(next(iter(columns.values()))),dtype=bool)
    guard([p['feature'] for p in path]);mask=np.ones(len(next(iter(columns.values()))),dtype=bool)
    for p in path:
        x=columns[p['feature']];mask &= np.isfinite(x)&((x<=p['threshold']) if p['operator']=='<=' else (x>p['threshold']))
    return mask


def condition_stats(y,cohort,condition,times):
    mask=cohort&condition;n=int(mask.sum());base=float(y[cohort].mean()) if cohort.any() else None
    rate=float(y[mask].mean()) if n else None;days=len(np.unique(times[mask]//86400))
    return dict(count=n,days=days,good_rate=rate,baseline_good_rate=base,lift=rate/base if base and rate is not None else None,
        adequate_support=n>=PROTOCOL['minimum_leaf'] and days>=PROTOCOL['minimum_report_days'])
