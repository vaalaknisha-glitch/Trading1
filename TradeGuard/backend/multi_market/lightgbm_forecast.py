"""Isolated CPU return/risk forecast. Never writes trading models or settings."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import time

import joblib
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error
from threadpoolctl import threadpool_limits

from .extended_dataset import DEFAULT_OUTPUT as DATASET, ROOT, utc, write_json

HOME=ROOT/'data/multi_market'
OUTPUT=HOME/'lightgbm_forecast'
VERSION='LGBM_RETURN_RISK_60M_V1'
TARGETS=('net_atr','mae_atr','net_p10_atr')
MODEL_CONFIG=dict(n_estimators=160,num_leaves=15,learning_rate=.05,min_child_samples=100,
                  reg_lambda=10.,max_bin=127,random_state=51011,deterministic=True,
                  force_col_wise=True,verbosity=-1,device_type='cpu')
REFERENCE_CONFIG=dict(max_iter=160,max_leaf_nodes=15,learning_rate=.05,min_samples_leaf=100,
                      l2_regularization=10.,max_bins=127,early_stopping=False,random_state=51011)


def sha_bytes(value):return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Contract:
    minutes:int=60
    fee:float=.0005
    slippage:float=.0002

    def __post_init__(self):
        if self.minutes<=0 or not 0<=self.fee<.1 or not 0<=self.slippage<.1:
            raise ValueError('Invalid forecast contract')


def outcomes(minutes,entry_after,available,atr,contract):
    """Only labels read future OHLC. Entry at next minute OPEN after receipt.

    Two independent hypothetical sides, held for a fixed horizon without barriers.
    Units are ATR, not stop-normalized R. No realized dynamic-exit PnL is claimed.
    """
    if not np.isfinite([entry_after,available,atr]).all() or atr<=0 or entry_after<available:
        raise ValueError('Invalid causal entry')
    index=int(np.searchsorted(minutes[:,0],entry_after));path=minutes[index:index+contract.minutes]
    expected=entry_after+np.arange(contract.minutes)*60
    if len(path)!=contract.minutes or not np.array_equal(path[:,0],expected):return None
    if not np.isfinite(path[:,:5]).all() or np.any(path[:,1:5]<=0):return None
    if np.any(path[:,2]<np.maximum(path[:,1],path[:,4])) or np.any(path[:,3]>np.minimum(path[:,1],path[:,4])):return None
    result=[]
    for d in (1,-1):
        entry=path[0,1]*(1+d*contract.slippage)
        exit_price=path[-1,4]*(1-d*contract.slippage)
        net=(d*(exit_price-entry)-contract.fee*(entry+exit_price))/atr
        worst=(path[:,3].min() if d==1 else path[:,2].max())*(1-d*contract.slippage)
        mae=max(0.,-(d*(worst-entry)-contract.fee*(entry+worst))/atr)
        result.append([net,mae])
    return np.asarray(result)


def features(frame,names):
    if len(names)!=len(set(names)) or not names or any(not n.startswith(('f_','e_')) for n in names):
        raise ValueError('Only declared point-in-time features allowed')
    x=frame.select(names).to_numpy().astype(float)
    x[~np.isfinite(x)]=np.nan
    return x


def split(candles,available,ends):
    unique=np.unique(candles)
    if len(unique)<10:raise ValueError('Insufficient chronological support')
    a,b=unique[int(len(unique)*.6)],unique[int(len(unique)*.8)]
    fit=(candles<a)&(ends<a)
    selection=(candles>=a)&(candles<b)&(ends<b)
    audit=(candles>=b)&(available>=b)
    if any(not m.any() for m in (fit,selection,audit)):raise ValueError('Empty purged split')
    return (fit,selection,audit),(float(a),float(b))


def usable_columns(x,fit):
    return np.asarray([j for j in range(x.shape[1]) if
        len(v:=x[fit,j][np.isfinite(x[fit,j])])>1 and v.min()!=v.max()],dtype=int)


def weights(times):
    _,inverse,counts=np.unique(times,return_inverse=True,return_counts=True)
    w=1./counts[inverse]
    return w/w.mean()


def evaluate(y,pred):
    metrics=dict(rows=len(y),rmse=float(np.sqrt(mean_squared_error(y[:,0],pred[:,0]))),
        mae=float(mean_absolute_error(y[:,0],pred[:,0])),
        risk_mae=float(mean_absolute_error(y[:,1],pred[:,1])),
        p10_pinball=float(mean_pinball_loss(y[:,0],pred[:,2],alpha=.1)),
        p10_observed_fraction=float(np.mean(y[:,0]<=pred[:,2])),
        p10_above_mean_fraction=float(np.mean(pred[:,2]>pred[:,0])),
        predicted_net_atr=float(pred[:,0].mean()),actual_net_atr=float(y[:,0].mean()),
        positive_forecast_count=int((pred[:,0]>0).sum()),positive_forecast_actual_net_atr=None,deciles=[])
    positive=pred[:,0]>0
    if positive.any():metrics['positive_forecast_actual_net_atr']=float(y[positive,0].mean())
    for i,ids in enumerate(np.array_split(np.argsort(pred[:,0],kind='stable'),10)):
        if len(ids):metrics['deciles'].append(dict(decile=i+1,count=len(ids),
            predicted_net_atr=float(pred[ids,0].mean()),actual_net_atr=float(y[ids,0].mean()),
            positive_outcome_rate=float((y[ids,0]>0).mean()),actual_mae_atr=float(y[ids,1].mean())))
    return metrics


def train_head(x,y,times,threads,family,target):
    kwargs=dict(loss='quantile',quantile=.1) if target=='net_p10_atr' else {}
    if family=='LGBM':
        kwargs=dict(objective='quantile',alpha=.1) if target=='net_p10_atr' else dict(objective='regression')
        model=LGBMRegressor(**MODEL_CONFIG,n_jobs=threads,**kwargs)
    else:model=HistGradientBoostingRegressor(**REFERENCE_CONFIG,**kwargs)
    with threadpool_limits(limits=threads):model.fit(x,y,sample_weight=weights(times))
    return model


def predict_models(models,x,threads):
    with threadpool_limits(limits=threads):p=np.column_stack([m.predict(x) for m in models])
    p[:,1]=np.maximum(0,p[:,1])
    return p


def freeze(output,dataset,home,threads):
    output.mkdir(parents=True,exist_ok=True)
    path=output/'manifest.json'
    if path.exists():
        manifest=json.loads(path.read_text(encoding='utf8'))
        if manifest['code_sha256']!=sha_bytes(Path(__file__).read_bytes()):
            raise ValueError('Experiment implementation changed; create a new run')
        return manifest
    if threads<1 or threads>6:raise ValueError('CPU budget must be 1..6 threads')
    snapshot=output/'features.parquet'
    if not snapshot.exists():
        raw=(dataset/'dataset.parquet').read_bytes()
        (output/'features.tmp').write_bytes(raw);(output/'features.tmp').replace(snapshot)
    schema_path=output/'schema.json'
    if not schema_path.exists():schema_path.write_bytes((dataset/'schema.json').read_bytes())
    schema=json.loads(schema_path.read_text(encoding='utf8'))
    db=sqlite3.connect((home/'state.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    row=db.execute("SELECT v FROM kv WHERE k='settings'").fetchone();db.close()
    settings=json.loads(row[0]) if row else {}
    contract=Contract(fee=settings.get('fee',.0005),slippage=settings.get('slippage',.0002))
    data=pl.read_parquet(snapshot)
    folder=output/'sources';folder.mkdir(exist_ok=True)
    sources={};missing=[]
    for symbol in sorted(data['symbol'].unique().to_list()):
        # A symbol is used only as a literal filename directly inside the cache.
        if any(c in symbol for c in '/\\:') or symbol in ('.','..'):raise ValueError('Invalid symbol path')
        source=home/'candles'/f'{symbol}.npy';target=folder/source.name
        if not target.exists():
            if not source.exists():missing.append(symbol);continue
            raw=source.read_bytes();np.load(io.BytesIO(raw),allow_pickle=False)
            target.write_bytes(raw)
        sources[symbol]=sha_bytes(target.read_bytes())
    manifest=dict(version=VERSION,created=time.time(),threads=threads,contract=asdict(contract),
        code_sha256=sha_bytes(Path(__file__).read_bytes()),dataset_sha256=sha_bytes(snapshot.read_bytes()),
        schema_sha256=sha_bytes(schema_path.read_bytes()),dataset_version=schema['version'],
        names=schema['core_features']+schema['extra_features'],core_names=schema['core_features'],
        sources=sources,missing_sources=missing,models=MODEL_CONFIG,reference=REFERENCE_CONFIG,
        split='60/20/20 unique candle timestamps; label end strictly before next partition',
        selection='Lowest selection RMSE of expected net ATR, separately LONG/SHORT; no test retuning',
        targets='60m fixed-horizon net ATR after fees/slippage, adverse excursion ATR, conditional net-return p10',
        activation='RESEARCH_ONLY; no automatic trading promotion')
    write_json(path,manifest)
    return manifest


def prepare(output,manifest):
    cache=output/'prepared.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:return {k:data[k] for k in data.files}
    frame=pl.read_parquet(output/'features.parquet').sort(['candle_closed_at','symbol'])
    x=features(frame,manifest['names']);contract=Contract(**manifest['contract'])
    if frame.unique(['symbol','candle_closed_at']).height!=frame.height:raise ValueError('Duplicate feature rows')
    symbols=frame['symbol'].to_numpy();available=frame['available_at'].to_numpy()
    starts=frame['entry_not_before'].to_numpy();candles=frame['candle_closed_at'].to_numpy()
    if not np.all((candles<=available)&(available<=starts)):raise ValueError('Future features')
    labels=np.full((len(frame),2,2),np.nan);excluded=Counter()
    for symbol in sorted(set(symbols)):
        ids=np.flatnonzero(symbols==symbol)
        if symbol not in manifest['sources']:excluded['NO_CANDLE_CACHE']+=len(ids);continue
        source=output/'sources'/f'{symbol}.npy'
        if sha_bytes(source.read_bytes())!=manifest['sources'][symbol]:raise ValueError('Frozen source changed')
        bars=np.load(source,allow_pickle=False)
        if bars.ndim!=2 or bars.shape[1]<5 or np.any(np.diff(bars[:,0])<=0):raise ValueError('Invalid candle order')
        atrs=frame['close'].to_numpy()*x[:,manifest['names'].index('f_5m_atr_fraction')]
        for i in ids:
            if not np.isfinite(atrs[i]) or atrs[i]<=0:excluded['MISSING_ATR']+=1;continue
            value=outcomes(bars,starts[i],available[i],atrs[i],contract)
            if value is None:excluded['MISSING_OR_GAPPED_FUTURE']+=1;continue
            labels[i]=value
    keep=np.isfinite(labels).all(axis=(1,2))
    result=dict(x=x[keep],y=labels[keep],symbols=symbols[keep].astype(str),
        available=available[keep],starts=starts[keep],candles=candles[keep],
        ends=starts[keep]+contract.minutes*60)
    with cache.with_suffix('.tmp').open('wb') as handle:np.savez_compressed(handle,**result)
    cache.with_suffix('.tmp').replace(cache)
    write_json(output/'preparation.json',dict(rows=int(keep.sum()),source_rows=len(frame),excluded=dict(excluded)))
    return result


def fit_and_select(output,data,manifest):
    freeze_path=output/'selection.json'
    if freeze_path.exists():
        selection=json.loads(freeze_path.read_text(encoding='utf8'))
        for key,info in selection['models'].items():
            if sha_bytes((output/f'{key}.joblib').read_bytes())!=info['sha256']:raise ValueError('Frozen model changed')
        return selection
    (fit,select,audit),boundaries=split(data['candles'],data['available'],data['ends'])
    if fit.sum()<500 or select.sum()<200 or audit.sum()<200:raise ValueError('Insufficient purged training/evaluation data')
    names=manifest['names'];models={};chosen={};threads=manifest['threads']
    for side_i,side in enumerate(('LONG','SHORT')):
        y=data['y'][:,side_i]
        for family,feature_set in [('LGBM','CORE'),('LGBM','EXTENDED'),('HGB','EXTENDED')]:
            key=f'{side}_{family}_{feature_set}';saved=output/f'{key}.joblib';info_path=output/f'{key}.json'
            if saved.exists() and info_path.exists():
                info=json.loads(info_path.read_text(encoding='utf8'))
                if sha_bytes(saved.read_bytes())!=info['sha256']:raise ValueError('Candidate checkpoint changed')
                models[key]=info;continue
            permitted=np.asarray([i for i,n in enumerate(names) if feature_set=='EXTENDED' or n in manifest['core_names']])
            selected=permitted[usable_columns(data['x'][:,permitted],fit)]
            if not len(selected):raise ValueError('No varying training features')
            x=data['x'][:,selected]
            started=time.perf_counter()
            heads=[train_head(x[fit],y[fit,1 if target=='mae_atr' else 0],data['candles'][fit],threads,family,target)
                   for target in TARGETS]
            fit_seconds=time.perf_counter()-started
            pred=predict_models(heads,x[select],threads)
            bundle=dict(version=VERSION,models=heads,columns=selected.tolist(),names=names,side=side,
                contract=manifest['contract'],status='RESEARCH_ONLY',threads=threads)
            temp=saved.with_suffix('.tmp');joblib.dump(bundle,temp);temp.replace(saved)
            importance=[]
            if family=='LGBM':
                gain=heads[0].booster_.feature_importance(importance_type='gain')
                importance=[dict(feature=names[selected[j]],gain=float(gain[j])) for j in np.argsort(-gain)[:15]]
            info=dict(sha256=sha_bytes(saved.read_bytes()),fit_seconds=fit_seconds,
                selection=evaluate(y[select],pred),used_features=len(selected),importance_train_gain=importance)
            write_json(info_path,info);models[key]=info
            print(json.dumps(dict(candidate=key,seconds=round(fit_seconds,2),selection_rmse=info['selection']['rmse'])),flush=True)
        chosen[side]=min((k for k in models if k.startswith(side+'_')),key=lambda k:(models[k]['selection']['rmse'],k))
    selection=dict(frozen_at=time.time(),boundaries=list(boundaries),chosen=chosen,models=models,
        partitions={label:dict(rows=int(mask.sum()),start_utc=utc(float(data['available'][mask].min())),
            last_observation_utc=utc(float(data['available'][mask].max())),last_outcome_utc=utc(float(data['ends'][mask].max())))
            for label,mask in zip(('FIT','SELECTION','AUDIT'),(fit,select,audit))})
    write_json(freeze_path,selection)
    return selection


def audit_once(output,data,manifest,selection):
    report_path=output/'report.json'
    if report_path.exists():return json.loads(report_path.read_text(encoding='utf8'))
    (fit,select,audit),_=split(data['candles'],data['available'],data['ends'])
    results={};prediction_columns={k:data[k][audit] for k in ('symbols','available','starts','ends')}
    for key,info in selection['models'].items():
        side=0 if key.startswith('LONG_') else 1
        bundle=joblib.load(output/f'{key}.joblib')
        p=predict_models(bundle['models'],data['x'][audit][:,bundle['columns']],manifest['threads'])
        results[key]=evaluate(data['y'][audit,side],p)
        for j,target in enumerate(TARGETS):prediction_columns[f'{key}_{target}']=p[:,j]
    for side_i,side in enumerate(('LONG','SHORT')):
        y=data['y'][:,side_i]
        constant=np.array([np.average(y[fit,0],weights=weights(data['candles'][fit])),
            np.average(y[fit,1],weights=weights(data['candles'][fit])),np.quantile(y[fit,0],.1)])
        results[side+'_CONSTANT']=evaluate(y[audit],np.tile(constant,(audit.sum(),1)))
        prediction_columns[side+'_actual_net_atr']=y[audit,0]
        prediction_columns[side+'_actual_mae_atr']=y[audit,1]
    pl.DataFrame(prediction_columns).write_parquet(output/'audit_predictions.parquet',compression='zstd')
    report=dict(version=VERSION,created=time.time(),status='RESEARCH_EVALUATED_NOT_DEPLOYED',
        selection=selection,metrics=results,contract=manifest['contract'],test_used_for_selection=False,
        limitations=['Only about a week of real context; overlapping labels and correlated coins',
            'Fixed 60m forecast, not dynamic-exit strategy performance or actual orders',
            'Historical bid/ask, funding payments and market impact not included in labels',
            'Recent-only evidence absent/constant in FIT is dropped; no zero filling',
            'p10 is an empirical quantile prediction, not a guaranteed loss bound',
            'Reference HGB is refit on matching targets/rows, not the active direction classifier',
            'One fixed configuration per family; no test-driven retuning or automatic promotion'])
    write_json(report_path,report)
    lines=['# LightGBM: прогноз доходности и риска',
        'Обучение и проверка завершены. Действующая торговая модель не заменена.',
        'Цель: результат через 60 минут в ATR после заданных издержек; это не доходность стратегии с динамическим выходом.',
        '', '| Модель | RMSE результата, ATR ↓ | MAE риска, ATR ↓ | Ошибка p10 ↓ | Обучение, сек |', '|---|---:|---:|---:|---:|']
    for key,m in results.items():
        seconds=selection['models'].get(key,{}).get('fit_seconds',0)
        lines.append(f"| {key} | {m['rmse']:.4f} | {m['risk_mae']:.4f} | {m['p10_pinball']:.4f} | {seconds:.2f} |")
    lines+=['','Выбор до финальной проверки: '+json.dumps(selection['chosen']),
        'CORE/EXTENDED используют одинаковые строки. HGB заново обучен на той же задаче для честного сравнения.',
        'Положительный прогноз не является командой входа. Квантили не гарантируют предел убытка.',
        'Подробные метрики, десятые доли прогнозов, разделение по времени и ограничения: report.json.']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return report


def predict_snapshot(bundle,core,extra,*,available_at,now):
    if not np.isfinite([available_at,now]).all() or not 0<=now-available_at<=90:
        return dict(status='STALE_OR_FUTURE',side=bundle['side'])
    names=bundle['names'];values={**core,**extra}
    if set(values)!=set(names) or any(n.startswith('o_') for n in values):raise ValueError('Forecast schema mismatch')
    x=np.asarray([[values[n] if values[n] is not None else np.nan for n in names]],dtype=float)
    x[~np.isfinite(x)]=np.nan
    p=predict_models(bundle['models'],x[:,bundle['columns']],bundle['threads'])[0]
    return dict(status='RESEARCH_ONLY',side=bundle['side'],horizon_minutes=bundle['contract']['minutes'],
        expected_net_atr=float(p[0]),expected_adverse_atr=float(p[1]),net_p10_atr=float(p[2]),
        quantile_above_mean=bool(p[2]>p[0]),missing_features=int(np.isnan(x).sum()),available_at=available_at)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUTPUT/'initial')
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args();started=time.time()
    import msvcrt
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/'training.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        write_json(args.run/'status.json',dict(state='PREPARING',started=started))
        try:
            manifest=freeze(args.run,DATASET,HOME,args.threads)
            data=prepare(args.run,manifest)
            write_json(args.run/'status.json',dict(state='TRAINING',rows=len(data['x']),started=started))
            selection=fit_and_select(args.run,data,manifest)
            write_json(args.run/'status.json',dict(state='AUDITING_FROZEN_MODELS',started=started))
            report=audit_once(args.run,data,manifest,selection)
            write_json(args.run/'status.json',dict(state=report['status'],runtime_seconds=time.time()-started,
                selected=selection['chosen'],finished=time.time()))
            print(json.dumps(dict(state=report['status'],rows=len(data['x']),runtime_seconds=time.time()-started)),flush=True)
        except Exception as exc:
            write_json(args.run/'status.json',dict(state='ERROR',error=type(exc).__name__+': '+str(exc)))
            raise


if __name__=='__main__':main()
