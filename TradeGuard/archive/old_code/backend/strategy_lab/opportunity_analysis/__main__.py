import hashlib
import json
from pathlib import Path
import time
from datetime import datetime,timezone
import numpy as np
import polars as pl
from .analysis import (EXTENDED,PROTOCOL,prepare,split,targets,guard,tree_features,fit_tree,leaves,univariate,condition_mask,condition_stats,auc)

SOURCE=Path('data/opportunity_miner/10a/dataset.parquet')
ROOT=Path('data/opportunity_miner/10b')


def write(name,obj):
    path=ROOT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def iso(t):return datetime.fromtimestamp(int(t),timezone.utc).isoformat()


def run():
    started=time.perf_counter();ROOT.mkdir(parents=True,exist_ok=True)
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest();frame=prepare(pl.read_parquet(SOURCE));times=frame['timestamp'].dt.epoch('s').to_numpy()
    discovery,validation,cut=split(times)
    names=sorted(n for n,d in frame.schema.items() if n.startswith('f_') and (d.is_numeric() or d==pl.Boolean));guard(names)
    columns={n:frame[n].cast(pl.Float64).to_numpy() for n in names}
    core=[n for n in names if n not in EXTENDED and np.isfinite(columns[n][discovery]).mean()>=PROTOCOL['core_discovery_coverage']]
    missing_extended=np.logical_and.reduce([np.isfinite(columns[n]) for n in EXTENDED])
    sets={'CORE':(core,np.ones(len(times),dtype=bool)),'EXTENDED':(core+EXTENDED,missing_extended),'CORE_MATCHED':(core,missing_extended)}
    manifest=dict(protocol=PROTOCOL,source_sha256=source_hash,cut=iso(cut),purged_rows=int((~discovery&~validation).sum()),
        discovery=dict(start=iso(times[discovery][0]),end=iso(times[discovery][-1]),rows=int(discovery.sum())),
        validation=dict(start=iso(times[validation][0]),end=iso(times[validation][-1]),rows=int(validation.sum())),
        feature_sets={k:v[0] for k,v in sets.items()},excluded_feature_columns=[n for n in names if n not in core+EXTENDED],
        excluded_non_numeric='timestamps and datetime provenance are never predictors',
        extended_available_ranges={k:dict(start=iso(times[m&missing_extended][0]),end=iso(times[m&missing_extended][-1]),rows=int((m&missing_extended).sum())) for k,m in [('discovery',discovery),('validation',validation)]})
    write('manifest.json',manifest)
    frozen={};discovery_features=[]
    # No validation labels are consumed until all discovery statistics/models freeze.
    for set_name,(features,available) in sets.items():
        pool=tree_features(features);x=np.column_stack([columns[n] for n in pool]);complete=np.isfinite(x).all(axis=1)&available
        for side in ('long','short'):
            y,eligible=targets(frame[f'o_60m_{side}_label'].to_numpy());mask=discovery&complete&eligible
            frozen[set_name+'_'+side]=fit_tree(x[mask],y[mask],pool)
            for horizon in (30,60,120):
                y,eligible=targets(frame[f'o_{horizon}m_{side}_label'].to_numpy());mask=discovery&available&eligible
                for name in features:discovery_features.append(dict(set=set_name,side=side,horizon=horizon,feature=name,discovery=univariate(columns[name],y,mask)))
    write('discovery_frozen.json',dict(models=frozen,univariate=discovery_features))
    freeze_hash=hashlib.sha256((ROOT/'discovery_frozen.json').read_bytes()).hexdigest()
    uni=[];conditions=[];baselines=[];models=[]
    for row in discovery_features:
        set_name=row['set'];available=sets[set_name][1];side=row['side'];h=row['horizon'];name=row['feature']
        y,eligible=targets(frame[f'o_{h}m_{side}_label'].to_numpy());v=univariate(columns[name],y,validation&available&eligible)
        d=row['discovery']['auc_higher_is_good'];a=v['auc_higher_is_good']
        uni.append(row|dict(validation=v,validation_auc_discovery_orientation=(a if d>=.5 else 1-a) if a is not None and d is not None else None,
            same_direction=(d-.5)*(a-.5)>0 if a is not None and d is not None else None))
    for set_name,(features,available) in sets.items():
        for side in ('long','short'):
            model=frozen[set_name+'_'+side];complete=np.logical_and.reduce([np.isfinite(columns[n]) for n in model['features']])&available
            for horizon in (30,60,120):
                label=frame[f'o_{horizon}m_{side}_label'].to_numpy();y,eligible=targets(label)
                for name,period in [('discovery',discovery),('validation',validation)]:
                    mask=period&available;counts={str(k):int(v) for k,v in zip(*np.unique(label[mask],return_counts=True))};binary=mask&eligible
                    classified=mask&np.isin(label,['POSITIVE','NEGATIVE','NEUTRAL'])
                    baselines.append(dict(set=set_name,side=side,horizon=horizon,period=name,counts=counts,
                        good_rate_binary=float(y[binary].mean()) if binary.any() else None,good_rate_including_neutral=float(y[classified].mean()) if classified.any() else None))
                predictions=np.full(len(times),np.nan)
                for i,leaf in enumerate(leaves(model['tree'])):
                    condition=condition_mask(columns,leaf['path']);predictions[condition]=leaf['good_rate'] if leaf['good_rate'] is not None else np.nan
                    d=condition_stats(y,discovery&complete&eligible,condition,times);v=condition_stats(y,validation&complete&eligible,condition,times)
                    conditions.append(dict(set=set_name,side=side,horizon=horizon,leaf=i,path=leaf['path'],discovery=d,validation=v,
                        direction_retained=(d['lift']-1)*(v['lift']-1)>0 if d['lift'] is not None and v['lift'] is not None else None))
                scores={}
                for name,period in [('discovery',discovery),('validation',validation)]:
                    mask=period&complete&eligible&np.isfinite(predictions);scores[name]=dict(count=int(mask.sum()),auc=auc(predictions[mask],y[mask]))
                models.append(dict(set=set_name,side=side,horizon=horizon,**scores))
    assert hashlib.sha256((ROOT/'discovery_frozen.json').read_bytes()).hexdigest()==freeze_hash
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    write('univariate.json',uni);write('conditions.json',conditions);write('baselines.json',baselines);write('model_diagnostics.json',models)
    checks=dict(source_unchanged=True,discovery_freeze_sha256=freeze_hash,feature_allowlist_verified=True,missing_evidence_imputed=False,
        validation_retuning=False,tree_max_depth=2,primary_60m_rules_reused_30m_120m=True,source_rows=len(times),runtime_seconds=time.perf_counter()-started)
    write('checks.json',checks)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':run()
