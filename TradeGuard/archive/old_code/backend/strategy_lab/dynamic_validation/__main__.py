import json
import time
import hashlib
from pathlib import Path
import polars as pl
from backend.market.models import utc_datetime
from ..validation.data import load_period
from ..dynamic_search.evaluate import Runner
from ..dynamic_search.space import digest, genome_hash, COSTS
from ..dynamic_search.research import write_json
from .core import ROOT,SOURCE,PERIODS,HASHES,LABEL,load_candidates,compact

def save(rows):
    frame=pl.DataFrame([dict(candidate=n,period=p,result_json=json.dumps(r,separators=(',',':'))) for (n,p),r in sorted(rows.items())])
    tmp=ROOT/'secondary_results.tmp'; frame.write_parquet(tmp,compression='zstd'); tmp.replace(ROOT/'secondary_results.parquet')

def main():
    started=time.perf_counter(); ROOT.mkdir(parents=True,exist_ok=True); candidates=load_candidates(); coverage={}
    # Audit all three datasets before any strategy evaluation. Existing caches only.
    for p,key in [(5,'TRAIN'),(6,'VALIDATION'),(7,'FINAL_TEST')]:
        candles,cov=load_period(key); del candles
        if (utc_datetime(cov['start']),utc_datetime(cov['end']))!=tuple(map(utc_datetime,PERIODS[p])): raise ValueError('Boundaries changed')
        coverage[str(p)]=cov
    manifest=dict(task='9E-C',label=LABEL,hashes=HASHES,strategies={n:s.model_dump(mode='json') for n,s in candidates.items()},
        source_fingerprints={f:hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in ['manifest.json','candidate_details.json','shortlist.json','walk_forward_results.parquet']},
        code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
        coverage=coverage,costs={n:c.model_dump(mode='json') for n,c in COSTS.items()},large_failure_threshold=-.15,
        planned_evaluations=12,mutations=0,searches=0,periods_reset_positions=True,warmup_bars=250,
        semantics='Unchanged 9E-A state machine and 9E-B Runner; flat boundaries; closed-trade chronological aggregation')
    manifest['fingerprint']=digest(manifest)
    if (ROOT/'manifest.json').exists() and json.loads((ROOT/'manifest.json').read_text())!=manifest: raise ValueError('Frozen manifest mismatch')
    write_json(ROOT/'manifest.json',manifest)
    print('COVERAGE COMPLETE',json.dumps(coverage),flush=True)
    rows={}
    if (ROOT/'secondary_results.parquet').exists():
        for row in pl.read_parquet(ROOT/'secondary_results.parquet').iter_rows(named=True): rows[(row['candidate'],row['period'])]=json.loads(row['result_json'])
    for p,key in [(5,'TRAIN'),(6,'VALIDATION'),(7,'FINAL_TEST')]:
        if all((n,p) in rows for n in candidates): continue
        candles,cov=load_period(key); runner=Runner(candles); a,b=map(utc_datetime,PERIODS[p])
        for n,s in candidates.items():
            if (n,p) in rows: continue
            before=genome_hash(s); tick=time.perf_counter()
            try:
                raw=runner.evaluate(s,a,b); result=compact(raw,s,p)
            except Exception as exc:
                result=dict(period=p,status='FAILED',error=repr(exc),label=LABEL)
            assert before==genome_hash(s)==HASHES[n]
            result['seconds']=time.perf_counter()-tick; rows[(n,p)]=result; save(rows)
            print('Completed',n,p,result['status'],flush=True)
    write_json(ROOT/'checks.json',dict(status='SECONDARY_EVALUATIONS_COMPLETE',evaluation_records=len(rows),completed=sum(r['status']=='COMPLETE' for r in rows.values()),
        hashes_verified=True,searches=0,mutations=0,downloads=0,live_state_writes=False,runtime_seconds=time.perf_counter()-started))

if __name__=='__main__': main()
