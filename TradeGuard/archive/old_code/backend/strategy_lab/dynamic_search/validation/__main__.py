"""Complete longitudinal validation without backward selection leakage or tuning."""
import hashlib
import json
import time
from datetime import datetime
from statistics import mean
from pathlib import Path
from backend.market.models import Candle
from backend.market.storage import ParquetCandleStore
from ...dynamic.models import StrategyV2
from ..prepare import ROOT, START, END
from ..space import windows, genome_hash, neighbors, digest, COSTS
from ..evaluate import Runner, summarize, reprice
from ..research import Checkpoints, write_json, aggregate, pareto, family
from ..__main__ import parquet

def eligible_windows(first, total):
    return range(first,total)

def main():
    started=time.perf_counter(); manifest=json.loads((ROOT/'manifest.json').read_text()); ws=windows(START,END)
    genomes={h:StrategyV2.model_validate(s) for h,s in json.loads((ROOT/'genomes.json').read_text()).items()}
    first={}
    for i in range(len(ws)):
        for h in json.loads((ROOT/f'window_{i}_selection.json').read_text())['hashes']: first.setdefault(h,i)
    protocol=dict(base_fingerprint=manifest['fingerprint'],cohorts=first,
        rule='All frozen selections continued unchanged through subsequent windows only. Never backfill earlier FORWARD for a later-selected policy.',
        correction='Initial per-window-only report lacked longitudinal evidence. Complete prospective validation; no new search, new parameters, or selection by forward performance.',
        frontier_rule='all four forward windows evaluated, positive >=3, forward closed trades >=100; existing Pareto dimensions and diversity unchanged',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    protocol['fingerprint']=digest(protocol)
    target=ROOT/'validation-manifest.json'
    if target.exists() and json.loads(target.read_text())!=protocol: raise ValueError('Validation protocol changed')
    write_json(target,protocol)
    for name in ('frontier','shortlist','summary','policy_family_summary','report'):
        suffix='.md' if name=='report' else '.json'; source=ROOT/(name+suffix); dest=ROOT/(name+'_initial'+suffix)
        if not dest.exists(): dest.write_bytes(source.read_bytes())
    candles={tf:[Candle.model_validate(r) for r in ParquetCandleStore(ROOT/'candles').read('ADAUSDT',iv).iter_rows(named=True)] for tf,iv in [('1m','1'),('5m','5'),('15m','15'),('1h','60')]}
    runner=Runner(candles); checkpoint=Checkpoints(ROOT/'checkpoints.sqlite',manifest['fingerprint']); new_evaluations=0
    def evaluate(s,a,b):
        nonlocal new_evaluations
        h=genome_hash(s); r=checkpoint.get(h,a,b)
        if r is not None: return {k:v for k,v in r.items() if k!='planned_trades'}
        before=time.perf_counter(); raw=runner.evaluate(s,a,b); r=summarize(raw,s); thirds=[[] for _ in range(3)]
        for p in raw['closed_trades']:
            i=min(2,int((datetime.fromisoformat(p['entry_at'])-a).total_seconds()/((b-a).total_seconds()/3)))
            thirds[i].append(reprice(p,s.direction,COSTS['MAKER_STRESS'])['net_R'])
        r['train_thirds']=[mean(v) if v else None for v in thirds]; r['seconds']=time.perf_counter()-before
        r['scenario_genome_hashes']={n:genome_hash(s.model_copy(update={'execution_policy':c})) for n,c in COSTS.items()}
        checkpoint.put(h,a,b,r); new_evaluations+=1
        return {k:v for k,v in r.items() if k!='planned_trades'}
    wf=[]; nr=[]
    for number,(h,first_window) in enumerate(first.items()):
        s=genomes[h]
        for wi in eligible_windows(first_window,len(ws)):
            w=ws[wi]; tr=evaluate(s,w['train_start'],w['train_end']); fr=evaluate(s,w['forward_start'],w['forward_end'])
            wf.append(dict(hash=h,window=wi,first_selected_window=first_window,phase='PROSPECTIVE_FORWARD',train=tr,forward=fr))
            for n in list(neighbors(s))[:4]:
                result=evaluate(n,w['forward_start'],w['forward_end'])
                nr.append(dict(hash=genome_hash(n),parent=h,window=wi,phase='NEIGHBOR',summary=result))
        if (number+1)%10==0: print('validated frozen cohorts',number+1,'/',len(first),flush=True)
    parquet(ROOT/'walk_forward_results.parquet',wf); parquet(ROOT/'neighbor_results.parquet',nr)
    rows=[]
    for h in first:
        n=[r['summary']['scenarios']['MAKER_STRESS']['net_expectancy_R'] for r in nr if r['parent']==h]
        r=aggregate(h,[r for r in wf if r['hash']==h],mean([v is not None and v>0 for v in n]) if n else None)
        if r: rows.append(r)
    eligible=[r for r in rows if r['evaluated_windows']==4 and r['positive_windows']>=3 and r['trades']>=100]
    frontier=pareto(eligible); selected=[]; families=set()
    for r in sorted(frontier,key=lambda r:(-r['worst_forward'],-r['median_forward'],r['hash'])):
        f=family(genomes[r['hash']]); key=(f['entry'],f['stop'],f['trail'])
        if key in families: continue
        families.add(key); selected.append(r|dict(strategy=genomes[r['hash']].model_dump(mode='json')))
        if len(selected)==20: break
    write_json(ROOT/'frontier.json',dict(candidates=frontier,all_evaluated=rows,validation_fingerprint=protocol['fingerprint']))
    write_json(ROOT/'shortlist.json',dict(production_approved=False,candidates=selected,frozen=True,validation_fingerprint=protocol['fingerprint']))
    fs={}; exits={}
    for r in wf:
        for k,v in family(genomes[r['hash']]).items():
            f=fs.setdefault(k+':'+v,dict(candidate_windows=0,trades=0,total_R=0,positive_windows=0)); m=r['forward']['scenarios']['MAKER_STRESS']
            f['candidate_windows']+=1; f['trades']+=m['trades']; f['total_R']+=m['net_total_R']; f['positive_windows']+=(m['net_expectancy_R'] or 0)>0
        for k,v in r['forward']['exit_counts'].items(): exits[k]=exits.get(k,0)+v
    for f in fs.values(): f['expectancy_R']=f['total_R']/f['trades'] if f['trades'] else None
    write_json(ROOT/'policy_family_summary.json',dict(descriptive_only=True,selection_biased=True,families=fs))
    summary=json.loads((ROOT/'summary_initial.json').read_text())
    summary.update(validation_fingerprint=protocol['fingerprint'],prospective_candidate_windows=len(wf),
        candidates_evaluated_all_four=sum(r['evaluated_windows']==4 for r in rows),
        maker_positive_at_least_one=sum(r['positive_windows']>=1 for r in rows),maker_positive_majority=sum(r['positive_windows']>=3 for r in rows),maker_positive_all=sum(r['positive_windows']==4 for r in rows),
        taker_positive_at_least_one=sum(any(v is not None and v>0 for v in r['taker_expectancies']) for r in rows),
        taker_positive_majority=sum(sum(v is not None and v>0 for v in r['taker_expectancies'])>=3 for r in rows),
        taker_positive_all=sum(len(r['taker_expectancies'])==4 and all(v is not None and v>0 for v in r['taker_expectancies']) for r in rows),
        neighbor_combinations=len(nr),neighbor_positive=sum((r['summary']['scenarios']['MAKER_STRESS']['net_expectancy_R'] or 0)>0 for r in nr),
        frontier=len(frontier),shortlist=len(selected),forward_exit_counts=exits)
    write_json(ROOT/'summary.json',summary)
    timing=json.loads((ROOT/'timing.json').read_text()); timing['prospective_validation_seconds']=time.perf_counter()-started; timing['new_validation_evaluations']=new_evaluations; write_json(ROOT/'timing.json',timing)
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
