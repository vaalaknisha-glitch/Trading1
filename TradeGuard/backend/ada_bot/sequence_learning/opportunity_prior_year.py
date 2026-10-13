"""Locked earlier-year chronological replication. Never uses later-year weights."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='6'
import hashlib
import io
from pathlib import Path
import time
from urllib.request import urlopen
from zipfile import ZipFile
import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from . import opportunity as target
from . import opportunity_compare as comparison
from . import regularized as reg
from .data import ROOT
from .runner import stamp
from ..evolution.features import build
from ..night_search import read,write

HOME=target.HOME.parent/'opportunity_prior_year_v1'
START=int(__import__('datetime').datetime.fromisoformat('2024-09-30T00:00:00+00:00').timestamp())
END=int(__import__('datetime').datetime.fromisoformat('2025-09-30T00:00:00+00:00').timestamp())
MONTHS=['2024-09','2024-10','2024-11','2024-12']+[f'2025-{m:02d}' for m in range(1,10)]
BASE='https://data.binance.vision/data/futures/um/monthly/klines/ADAUSDT/1m/'
CONFIG=dict(comparison.SETTINGS['boosting'],max_iter=50,random_state=comparison.SETTINGS['seed'])


def validate_minutes(a,start,end):
    if a.shape!=(int((end-start)//60),8):raise ValueError('MINUTE_COUNT')
    if not np.array_equal(a[:,0],np.arange(start,end,60)):raise ValueError('MINUTE_GAP_OR_DUPLICATE')
    if not np.isfinite(a).all():raise ValueError('NONFINITE_MARKET_DATA')
    o,h,l,c,v,trades,buy=(a[:,j] for j in range(1,8))
    if np.any((l<=0)|(h<o)|(h<c)|(l>o)|(l>c)|(v<0)|(trades<0)|(buy<0)|(buy>v+1e-6)):
        raise ValueError('INVALID_OHLCV')


def decode_archive(blob):
    with ZipFile(io.BytesIO(blob)) as archive:
        files=archive.infolist()
        if len(files)!=1 or not files[0].filename.endswith('.csv') or files[0].file_size>100_000_000:
            raise ValueError('ARCHIVE_FORMAT')
        content=archive.read(files[0])
    header=not content.split(b',',1)[0].strip().isdigit()
    frame=pl.read_csv(io.BytesIO(content),has_header=header,infer_schema_length=1000)
    if frame.width!=12:raise ValueError('KLINE_COLUMNS')
    data=frame.select([frame.columns[j] for j in (0,1,2,3,4,5,8,9)]).cast(pl.Float64).to_numpy().copy()
    data[:,0]/=1000  # USD-M futures archive timestamps are milliseconds.
    return data


def fetch(url,path):
    if path.exists():return path.read_bytes()
    with urlopen(url,timeout=40) as response:blob=response.read(50_000_001)
    if len(blob)>50_000_000:raise ValueError('ARCHIVE_SIZE_UNEXPECTED')
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(blob);temp.replace(path)
    return blob


def prepare(notify):
    cache=HOME/'archives';cache.mkdir(exist_ok=True)
    chunks=[];sources=[]
    for month in MONTHS:
        notify(dict(stage='ARCHIVES',month=month))
        name=f'ADAUSDT-1m-{month}.zip';url=BASE+name
        checksum=fetch(url+'.CHECKSUM',cache/(name+'.CHECKSUM')).decode().split()[0]
        blob=fetch(url,cache/name)
        actual=hashlib.sha256(blob).hexdigest()
        if actual!=checksum:raise ValueError('ARCHIVE_CHECKSUM_MISMATCH: '+month)
        sources.append(dict(month=month,url=url,bytes=len(blob),sha256=actual))
        a=decode_archive(blob);chunks.append(a[(a[:,0]>=START-3*86400)&(a[:,0]<END)])
    minutes=np.concatenate(chunks);validate_minutes(minutes,START-3*86400,END)
    source_hash=hashlib.sha256(minutes.tobytes()).hexdigest()
    path=HOME/'prepared.npz';manifest_path=HOME/'features.json'
    if path.exists() and manifest_path.exists():
        manifest=read(manifest_path)
        if manifest['source_hash']!=source_hash:raise ValueError('PREPARED_SOURCE_CHANGED')
        with np.load(path) as z:data={k:z[k] for k in z.files}
        return data,manifest
    notify(dict(stage='FEATURES',minutes=len(minutes)))
    times,x,names,closes=build(minutes)
    expected=read(target.HOME/'plan.json')['features']
    if names!=expected:raise ValueError('FEATURE_SET_CHANGED')
    keep=(times>=START)&(times<=END)
    times=times[keep];x=x[keep].astype(np.float32);closes=closes[keep]
    y,status,first=target.labels(minutes,times,closes,x[:,names.index('f_5m_atr_fraction')]*closes)
    data=dict(times=times,x=x,y=y,status=status,first_event_minute=first)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**data)
    temp.replace(path)
    manifest=dict(source_hash=source_hash,archives=sources,compressed_bytes=sum(s['bytes'] for s in sources),
        minute_range=[stamp(minutes[0,0]),stamp(minutes[-1,0]+60)],minute_count=len(minutes),coverage=1.,
        features=names,rows=len(times),range=[stamp(times[0]),stamp(times[-1])],
        missing_features={n:float(np.isnan(x[:,j]).mean()) for j,n in enumerate(names)},
        missing_labels=(status==-1).sum(0).tolist())
    write(manifest_path,manifest);return data,manifest


def train_fixed(x,y,fit,folder,notify):
    """Only early rows enter fitting. No selection/tuning against any later period."""
    models=[];records=[]
    for j,h in enumerate(target.CONTRACT['horizons_minutes']):
        path=folder/f'model_{h}.joblib';meta=folder/f'model_{h}.json'
        notify(dict(stage='TRAINING',horizon=h))
        if path.exists() and meta.exists():
            record=read(meta)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('MODEL_CHANGED')
            model=joblib.load(path)
        else:
            model=HistGradientBoostingClassifier(**CONFIG);model.fit(x[fit],y[fit,j,0]>0)
            record=dict(horizon=h,config=CONFIG,sha256=comparison.save_model(path,model));write(meta,record)
        models.append(model);records.append(record)
    return models,records


def metrics_with_ties(y,p,base):
    rows=target.metrics(y,p,base)
    for r in rows:
        for t in r['top']:
            if t['tied_at_cutoff']:
                t.update(good_rate=None,lift=None,available=False,reason='identical probabilities; no ranked top subset')
            else:t['available']=True
    return rows


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    if (HOME/'summary.json').exists():return
    began=time.monotonic()
    def notify(s):write(HOME/'status.json',dict(**s,updated_at=time.time(),elapsed_seconds=time.monotonic()-began))
    old_models={str(h):hashlib.sha256((comparison.HOME/'boosting'/f'model_{h}.joblib').read_bytes()).hexdigest()
                for h in target.CONTRACT['horizons_minutes']}
    plan=dict(range=[stamp(START),stamp(END)],warmup_days=3,config=CONFIG,seed=CONFIG['random_state'],
        label_contract=target.CONTRACT,splits=[.5,.6,.7,.8,1.],maturity_purge_seconds=21600,
        primary_horizon_minutes=30,feature_count=243,calibration=reg.SETTINGS['calibration'],
        calibration_penalty=reg.SETTINGS['calibration_penalty'],old_model_hashes=old_models,
        code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     (Path(__file__),Path(target.__file__),Path(reg.__file__),Path(comparison.__file__),
                      Path(__file__).parents[1]/'evolution/features.py')},
        no_tuning=True,source=BASE,
        caveat='Different earlier year; chronological retraining of fixed configuration, not evaluation of later-trained weights. Research choice still informed by later-year experiments.')
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('FROZEN_PLAN_CHANGED')
    write(HOME/'plan.json',plan)  # before downloading/preparing or inspecting period outcomes
    data,manifest=prepare(notify);times,x,y=data['times'],data['x'],data['y']
    idx=reg.splits(times,y)
    ranges={k:[stamp(times[v[0]]),stamp(times[v[-1]])] for k,v in idx.items()}
    write(HOME/'split.json',dict(ranges=ranges,sizes={k:len(v) for k,v in idx.items()}))
    models,records=train_fixed(x,y,idx['fit'],HOME,notify)
    write(HOME/'frozen_models.json',records)
    notify(dict(stage='CALIBRATING'))
    cp=np.column_stack([m.predict_proba(x[idx['calibration']])[:,1] for m in models])
    params=reg.calibrate_fit(cp,y[idx['calibration']]);write(HOME/'frozen_calibrator.json',params)
    base=(y[idx['calibration'],:,0]>0).mean(0);results={}
    for period in ('confirmation','final'):
        notify(dict(stage='EVALUATING',period=period));ii=idx[period];path=HOME/(period+'.npz')
        if path.exists():
            with np.load(path) as z:
                if not np.array_equal(z['times'],times[ii]):raise ValueError('PREDICTION_ALIGNMENT')
                if z['hashes'].tolist()!=[r['sha256'] for r in records]:raise ValueError('PREDICTION_MODEL_CHANGED')
                if not np.array_equal(z['calibrator'],params):raise ValueError('CALIBRATOR_CHANGED')
                p=z['raw_probability'];q=z['calibrated_probability']
        else:
            p=np.column_stack([m.predict_proba(x[ii])[:,1] for m in models]);q=reg.calibrate(p,params)
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,times=times[ii],raw_probability=p,calibrated_probability=q,
                hashes=np.array([r['sha256'] for r in records]),calibrator=params)
            temp.replace(path)
        results[period]=dict(raw=metrics_with_ties(y[ii],p,base),calibrated=metrics_with_ties(y[ii],q,base),
                            versus_constant=reg.paired_ci(times[ii],y[ii,:,0]>0,q,base))
    unchanged=old_models=={str(h):hashlib.sha256((comparison.HOME/'boosting'/f'model_{h}.joblib').read_bytes()).hexdigest()
                           for h in target.CONTRACT['horizons_minutes']}
    if not unchanged:raise ValueError('PRIOR_MODEL_CHANGED')
    previous=read(comparison.HOME/'summary.json')['results']['boosting']
    counts={k:{str(h):{label:int(np.sum(data['status'][v,j]==code)) for code,label in
             ((1,'GOOD'),(0,'ADVERSE'),(2,'TIMEOUT'),(3,'AMBIGUOUS'))}
             for j,h in enumerate(target.CONTRACT['horizons_minutes'])} for k,v in idx.items()}
    summary=dict(plan=plan,coverage=manifest,ranges=ranges,counts=counts,results=results,
                 previous_year_comparison=previous,runtime_seconds=time.monotonic()-began,
                 previous_models_unchanged=unchanged,
                 limitations=[plan['caveat'],'One asset, one seed, overlapping labels; day-bootstrap approximate.',
                     'Fixed assumed costs, no real execution/spread/funding or account returns.',
                     'No strategy filters, entry thresholds, exits or live deployment.'])
    report(summary);write(HOME/'summary.json',summary);notify(dict(stage='COMPLETE'))


def report(s):
    lines=['# Проверка зафиксированного бустинга на другом году','',
        'История: 30.09.2024–30.09.2025; 243 прежних признака, прежняя LONG-цель и 50 шагов бустинга.',
        'Модели обучены заново только на ранней половине этого года. Настройки не подбирались.',
        '', '| Период | Горизонт | GOOD | AUC | PR AUC | Brier | Константа | GOOD top 10% / lift |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for period in ('confirmation','final'):
        for r in s['results'][period]['calibrated']:
            t=r['top'][0];tail=f"{t['good_rate']:.2%} / {t['lift']:.2f}" if t['available'] else '— одинаковые прогнозы'
            lines.append(f"| {period} | {r['horizon_minutes']} мин | {r['good_rate']:.2%} | {r['auc']:.4f} | {r['pr_auc']:.4f} | {r['brier']:.5f} | {r['constant_brier']:.5f} | {tail} |")
    lines+=['','Точные UTC-периоды:','',str(s['ranges']),
        '', 'Источник: [официальный архив Binance USD-M](https://github.com/binance/binance-public-data). Все ZIP проверены по официальным SHA-256.',
        'Сырые и калиброванные вероятности, top 10/5/2/1%, ≥70% и интервалы Brier — в summary.json.',
        'Внутренний отрезок проверки оставлен неиспользованным: число шагов 50 уже зафиксировано, нового подбора нет.',
        *s['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    try:
        with threadpool_limits(limits=6):run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
