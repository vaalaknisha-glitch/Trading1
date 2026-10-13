import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import hashlib
import json
from pathlib import Path
import time
import joblib
import numpy as np
import polars as pl
import sklearn
from threadpoolctl import threadpool_limits
from ..opportunity_analysis.analysis import prepare,targets,EXTENDED,guard
from .modeling import PROTOCOL,fit,predict,evaluate,metrics,interpret

ROOT=Path('data/opportunity_miner/10c')
SOURCE=Path('data/opportunity_miner/10a/dataset.parquet')
SPLIT=Path('data/opportunity_miner/10b/manifest.json')


def write(name,obj):
    p=ROOT/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)


def arrays(frame,names,extended,side):
    guard(names)
    if extended:frame=frame.filter(pl.all_horizontal([pl.col(n).is_not_null() for n in EXTENDED]))
    y,eligible=targets(frame[f'o_60m_{side}_label'].to_numpy())
    x=np.column_stack([frame[n].cast(pl.Float64).to_numpy() for n in names])
    return x[eligible],y[eligible],frame['timestamp'].dt.epoch('s').to_numpy()[eligible]


def main():
    from datetime import datetime
    start=time.perf_counter();ROOT.mkdir(parents=True,exist_ok=True)
    split=json.loads(SPLIT.read_text());source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest();assert source_hash==split['source_sha256']
    manifest=dict(protocol=PROTOCOL,source_sha256=source_hash,split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        split={k:split[k] for k in ('discovery','validation','purged_rows')},feature_sets=split['feature_sets'],sklearn_version=sklearn.__version__,
        code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    if (ROOT/'manifest.json').exists():assert json.loads((ROOT/'manifest.json').read_text())==manifest
    else:write('manifest.json',manifest)
    frame=prepare(pl.read_parquet(SOURCE))
    discovery=frame.filter(pl.col('timestamp')<=datetime.fromisoformat(split['discovery']['end']))
    models={};training={};explanations={}
    for group in ('CORE','EXTENDED','CORE_MATCHED'):
        names=split['feature_sets'][group]
        for side in ('long','short'):
            x,y,t=arrays(discovery,names,group!='CORE',side)
            for kind in ('Logistic','Boosting'):
                key=group+'_'+side+'_'+kind;path=ROOT/(key+'.joblib')
                if path.exists():bundle=joblib.load(path)
                else:
                    bundle,cal=fit(x,y,t,names,kind);joblib.dump(bundle,path)
                models[key]=bundle;training[key]=bundle['info']
                if kind=='Boosting':
                    ep=ROOT/(key+'_interpretation.json')
                    if ep.exists():explanations[key]=json.loads(ep.read_text())
                    else:
                        cal=np.flatnonzero(t>=bundle['info']['calibration_first']);explanations[key]=interpret(bundle,x[cal],y[cal],names);write(ep.name,explanations[key])
                print('FROZEN',key,flush=True)
    write('training.json',training)
    freeze={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.joblib')};write('model_freeze.json',freeze)
    # Validation labels/predictions are only consumed after every model is saved.
    validation=frame.filter(pl.col('timestamp')>=datetime.fromisoformat(split['validation']['start']))
    results={};predictions=[]
    for key,bundle in models.items():
        group,side,kind=key.rsplit('_',2);names=bundle['info']['features'];x,y,t=arrays(validation,names,group!='CORE',side)
        p,raw=predict(bundle,x);results[key]=evaluate(y,p,t,bundle['info']['discovery_baseline']);results[key]['raw_uncalibrated']=metrics(y,raw)
        predictions.append(pl.DataFrame(dict(model=[key]*len(y),timestamp_s=t,good=y,probability=p,raw_probability=raw)))
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in freeze.items())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    write('results.json',results);pl.concat(predictions).write_parquet(ROOT/'validation_predictions.parquet',compression='zstd')
    write('checks.json',dict(source_unchanged=True,model_freeze_unchanged=True,no_validation_during_fit=True,features_guarded=True,
        unavailable_extended_evidence_excluded_not_zero=True,chronology_and_purge_asserted=True,runtime_seconds=time.perf_counter()-start,models=len(models)))
    print('COMPLETE',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
