"""CLI: freeze, smoke, benchmark, then resumable independent rolling searches."""
import argparse
import hashlib
import json
import time
from datetime import timedelta, datetime
from pathlib import Path
from statistics import mean
import polars as pl
from backend.market.models import Candle
from backend.market.storage import ParquetCandleStore
from .prepare import ROOT, START, END
from .space import SPACE, COSTS, generate, windows, digest, genome_hash, canonical, neighbors
from .evaluate import Runner, summarize, reprice
from .research import Checkpoints, write_json, screen_ok, train_ok, prune, family, aggregate, pareto

def freeze():
    coverage=json.loads((ROOT/'coverage.json').read_text())
    paths=list(Path('backend/strategy_lab/dynamic_search').glob('*.py'))+list(Path('backend/strategy_lab/dynamic').glob('*.py'))
    code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    manifest=dict(version='9E-B-1',space=SPACE,seed=99051,mutation_seed=99052,requested_budget=20000,
        timing_budget_seconds=7200,screen_days=7,screen_min_trades=3,screen_min_expectancy=-.5,full_train_cap=64,
        train_min_trades_per_window=25,train_positive_thirds=2,mutation_parents=8,mutation_limit_per_parent=4,
        forward_cap=20,neighbors_per_parent=4,shortlist_limit=20,
        windows=[{k:v.isoformat() for k,v in w.items()} for w in windows(START,END)],coverage=coverage,
        costs={k:v.model_dump(mode='json') for k,v in COSTS.items()},code=code,
        protocol='Each window samples same frozen pool; pruning/mutation solely its TRAIN; FORWARD never changes that window. Neighborhood diagnostics never replace parent.',
        budgets='Benchmark 500 uses same 7-day TRAIN screen as first window; reuse completed tuples. Two-hour projected broad-screen budget after caching; full-train/forward additional.',
        structure='5m confirmed swings 3/3; no future pivots; opposing nearest confirmed historical swing, not live orderbook',
        flat_boundaries=True,secondary_check=False)
    manifest['fingerprint']=digest(manifest)
    path=ROOT/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old!=manifest: raise ValueError('Manifest differs: refuse to overwrite frozen experiment')
    else: write_json(path,manifest)
    return manifest

def parquet(path,rows):
    # Nested metrics remain JSON strings, stable compact schema across nulls.
    flat=[dict(hash=r['hash'],window=r.get('window',-1),phase=r.get('phase',''),result_json=json.dumps(r,separators=(',',':'))) for r in rows]
    frame=pl.DataFrame(flat) if flat else pl.DataFrame(schema={'hash':pl.String,'window':pl.Int64,'phase':pl.String,'result_json':pl.String})
    temporary=path.with_suffix('.tmp'); frame.write_parquet(temporary,compression='zstd'); temporary.replace(path)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['benchmark','run'],default='benchmark'); args=parser.parse_args()
    started=time.perf_counter(); manifest=freeze(); ws=windows(START,END)
    candles={tf:[Candle.model_validate(r) for r in ParquetCandleStore(ROOT/'candles').read('ADAUSDT',iv).iter_rows(named=True)] for tf,iv in [('1m','1'),('5m','5'),('15m','15'),('1h','60')]}
    runner=Runner(candles); checkpoint=Checkpoints(ROOT/'checkpoints.sqlite',manifest['fingerprint']); pool=generate(20000,manifest['seed'])
    init_seconds=time.perf_counter()-started; measured=[]
    def evaluate(s,a,b):
        h=genome_hash(s); cached=checkpoint.get(h,a,b)
        if cached is not None: return cached
        before=time.perf_counter(); raw=runner.evaluate(s,a,b); result=summarize(raw,s)
        thirds=[[] for _ in range(3)]
        for p in raw['closed_trades']:
            # Entry-cohort thirds; all outcomes end before TRAIN boundary.
            index=min(2,int((datetime.fromisoformat(p['entry_at'])-a).total_seconds()/((b-a).total_seconds()/3)))
            thirds[index].append(reprice(p,s.direction,COSTS['MAKER_STRESS'])['net_R'])
        result['train_thirds']=[mean(v) if v else None for v in thirds]
        result['seconds']=time.perf_counter()-before
        result['scenario_genome_hashes']={n:genome_hash(s.model_copy(update={'execution_policy':c})) for n,c in COSTS.items()}
        checkpoint.put(h,a,b,result); measured.append(result['seconds']); return result
    a=ws[0]['train_start']; b=a+timedelta(days=7)
    benchmark=[]
    for i,s in enumerate(pool[:500]):
        benchmark.append(evaluate(s,a,b))
        if (i+1)%100==0: print('benchmark completed',i+1,flush=True)
    timing=dict(initialization_seconds=init_seconds,smoke_100_seconds=sum(r['seconds'] for r in benchmark[:100]),
        benchmark_500_seconds=sum(r['seconds'] for r in benchmark),benchmark_candidates=500,
        projected_20000_four_screens_seconds=sum(r['seconds'] for r in benchmark)/500*20000*4)
    estimate=timing['projected_20000_four_screens_seconds']
    budget=min(20000,max(500,int(7200/max(estimate,1)*20000)//100*100))
    budget_path=ROOT/'budget.json'
    if budget_path.exists(): budget=json.loads(budget_path.read_text())['actual_budget']
    else: write_json(budget_path,dict(actual_budget=budget,reason='Full target practical' if budget==20000 else 'Cached stateful benchmark exceeds frozen two-hour broad-screen compute allowance',timing=timing))
    write_json(ROOT/'timing.json',timing)
    print('TIMING',json.dumps(timing),'BUDGET',budget,flush=True)
    if args.mode=='benchmark': return
    all_candidates={genome_hash(s):s for s in pool[:budget]}; stage_rows=[]; wf=[]; nr=[]; counts=[]
    for wi,w in enumerate(ws):
        wa=w['train_start']; wb=w['train_end']; screen=[]
        for i,s in enumerate(pool[:budget]):
            r=evaluate(s,wa,wa+timedelta(days=7))
            stage_rows.append(dict(hash=genome_hash(s),window=wi,phase='SCREEN',summary={k:v for k,v in r.items() if k!='planned_trades'}))
            if screen_ok(r): screen.append((s,r))
            if (i+1)%500==0: print('window',wi+1,'screen',i+1,'/',budget,flush=True)
        promoted=prune(screen,manifest['full_train_cap']); full=[]
        for s,_ in promoted:
            r=evaluate(s,wa,wb); full.append((s,r))
            stage_rows.append(dict(hash=genome_hash(s),window=wi,phase='FULL_TRAIN',summary={k:v for k,v in r.items() if k!='planned_trades'}))
        robust=[(s,r) for s,r in full if train_ok(r)]
        # Freeze TRAIN-only parents before generating a bounded local phase.
        parents=prune(robust,manifest['mutation_parents']); mutation=[]
        parent_path=ROOT/f'window_{wi}_phase_c.json'
        phase=dict(parents=[genome_hash(s) for s,r in parents],source='TRAIN_ONLY')
        if parent_path.exists() and json.loads(parent_path.read_text())!=phase: raise ValueError('Phase C mismatch')
        write_json(parent_path,phase)
        seen={genome_hash(s) for s,r in full}
        for s,_ in parents:
            for n in list(neighbors(s))[:manifest['mutation_limit_per_parent']]:
                h=genome_hash(n)
                if h in seen: continue
                seen.add(h); all_candidates[h]=n; r=evaluate(n,wa,wb); mutation.append((n,r))
                stage_rows.append(dict(hash=h,window=wi,phase='LOCAL_TRAIN',summary={k:v for k,v in r.items() if k!='planned_trades'}))
        eligible=robust+[(s,r) for s,r in mutation if train_ok(r)]
        selected=prune(eligible,manifest['forward_cap'])
        selection=dict(hashes=[genome_hash(s) for s,r in selected],train_end=wb.isoformat())
        select_path=ROOT/f'window_{wi}_selection.json'
        if select_path.exists() and json.loads(select_path.read_text())!=selection: raise ValueError('Window selection mismatch')
        write_json(select_path,selection)
        for s,tr in selected:
            fr=evaluate(s,w['forward_start'],w['forward_end'])
            wf.append(dict(hash=genome_hash(s),window=wi,phase='FORWARD',train={k:v for k,v in tr.items() if k!='planned_trades'},forward={k:v for k,v in fr.items() if k!='planned_trades'}))
            # Prespecified immediate neighbors are diagnostics; original stays fixed.
            for n in list(neighbors(s))[:manifest['neighbors_per_parent']]:
                h=genome_hash(n); all_candidates[h]=n; result=evaluate(n,w['forward_start'],w['forward_end'])
                nr.append(dict(hash=h,parent=genome_hash(s),window=wi,phase='NEIGHBOR',summary={k:v for k,v in result.items() if k!='planned_trades'}))
        counts.append(dict(window=wi,broad=budget,screen_pass=len(screen),full_train=len(full),robust_train=len(robust),local_mutations=len(mutation),forward=len(selected)))
        parquet(ROOT/'candidate_results.parquet',stage_rows); parquet(ROOT/'walk_forward_results.parquet',wf); parquet(ROOT/'neighbor_results.parquet',nr)
        write_json(ROOT/'stage_counts.json',counts)
        print('WINDOW COMPLETE',json.dumps(counts[-1]),flush=True)
    grouped={}
    for r in wf: grouped.setdefault(r['hash'],[]).append(r)
    aggregate_rows=[]
    for h,rows in grouped.items():
        ns=[r['summary']['scenarios']['MAKER_STRESS']['net_expectancy_R'] for r in nr if r['parent']==h]
        survival=mean([v is not None and v>0 for v in ns]) if ns else None
        r=aggregate(h,rows,survival)
        if r: aggregate_rows.append(r)
    # Missing windows are NOT inferred positive; robust frontier requires all four.
    eligible=[r for r in aggregate_rows if r['evaluated_windows']==len(ws) and r['positive_windows']>=3 and r['trades']>=100]
    frontier=pareto(eligible); shortlist=[]; buckets=set()
    for r in sorted(frontier,key=lambda r:(-r['worst_forward'],-r['median_forward'],r['hash'])):
        f=family(all_candidates[r['hash']]); key=(f['entry'],f['stop'],f['trail'])
        if key in buckets: continue
        buckets.add(key); shortlist.append(r|dict(strategy=all_candidates[r['hash']].model_dump(mode='json')))
        if len(shortlist)==20: break
    write_json(ROOT/'frontier.json',dict(candidates=frontier,eligibility='evaluated all 4, positive >=3, forward trades>=100',all_evaluated=aggregate_rows))
    write_json(ROOT/'shortlist.json',dict(production_approved=False,candidates=shortlist,frozen=True))
    families={}
    for r in wf:
        for k,v in family(all_candidates[r['hash']]).items():
            key=k+':'+v; m=r['forward']['scenarios']['MAKER_STRESS']
            f=families.setdefault(key,dict(candidate_windows=0,trades=0,total_R=0,positive_windows=0))
            f['candidate_windows']+=1; f['trades']+=m['trades']; f['total_R']+=m['net_total_R']; f['positive_windows']+=(m['net_expectancy_R'] or 0)>0
    for f in families.values(): f['expectancy_R']=f['total_R']/f['trades'] if f['trades'] else None
    write_json(ROOT/'policy_family_summary.json',dict(descriptive_only=True,selection_biased=True,families=families))
    write_json(ROOT/'genomes.json', {h:s.model_dump(mode='json') for h,s in all_candidates.items()})
    timing['run_process_seconds']=time.perf_counter()-started; timing['new_evaluation_seconds']=sum(measured)
    write_json(ROOT/'timing.json',timing)
    exits={}
    for r in wf:
        for k,v in r['forward']['exit_counts'].items(): exits[k]=exits.get(k,0)+v
    summary=dict(fingerprint=manifest['fingerprint'],budget=budget,counts=counts,unique_forward_candidates=len(grouped),
        maker_positive_at_least_one=sum(r['positive_windows']>=1 for r in aggregate_rows),
        maker_positive_majority=sum(r['positive_windows']>=3 for r in aggregate_rows),
        maker_positive_all=sum(r['positive_windows']==4 for r in aggregate_rows),
        taker_positive_at_least_one=sum(any(v is not None and v>0 for v in r['taker_expectancies']) for r in aggregate_rows),
        taker_positive_majority=sum(sum(v is not None and v>0 for v in r['taker_expectancies'])>=3 for r in aggregate_rows),
        taker_positive_all=sum(len(r['taker_expectancies'])==4 and all(v is not None and v>0 for v in r['taker_expectancies']) for r in aggregate_rows),
        neighbor_combinations=len(nr),neighbor_positive=sum((r['summary']['scenarios']['MAKER_STRESS']['net_expectancy_R'] or 0)>0 for r in nr),
        frontier=len(frontier),shortlist=len(shortlist),forward_exit_counts=exits)
    write_json(ROOT/'summary.json',summary)
    report='# 9E-B — offline dynamic research\n\n'+json.dumps(summary,indent=2)+'\n\nLimitations: four rolling windows overlap TRAIN; independent window selections, missing forward evaluations are unknown; selection and multiple testing bias; no pristine final test; market-reference execution with cost overlays, no fill-probability/queue model; confirmed historical swings are not live liquidity; closed-trade metrics exclude boundary open positions (counts retained); exit-bar MFE/MAE lower bounds; max DD is closed-trade R drawdown; no DCA or live trading. No production approval.\n'
    (ROOT/'report.md').write_text(report,encoding='utf-8')
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
