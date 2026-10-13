import argparse
import hashlib
import json
import time
import zlib
from datetime import timedelta
from pathlib import Path
from statistics import mean,median,pvariance
import polars as pl
from ..dynamic.models import StrategyV2
from ..dynamic_search.space import SPACE,COSTS,digest,generate,genome_hash,neighbors
from ..dynamic_search.research import Checkpoints,write_json
from ..dynamic_search.evaluate import Runner
from ..dynamic_validation.core import load_candidates
from ..evaluator import metrics
from .data import History
from .protocol import PROTOCOL,windows,choose,eligible_original,forward_equity,drift
from .engine import pack,screen_ok,prune,regime

ROOT=Path('data/strategy_lab/adaptive/9f_a')

def safe_forward(index,start,end,result,h):
    return dict(index=index,phase='FORWARD',start=start.isoformat(),end=end.isoformat(),hash=h,
        summary={k:v for k,v in result.items() if k not in ('closed_positions','open_position','flows')},flows=result['flows'])

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['benchmark','run'],default='benchmark'); args=parser.parse_args()
    started=time.perf_counter(); ROOT.mkdir(parents=True,exist_ok=True); history=History(); ws=windows(history.start,history.end)
    code_paths=list(Path(__file__).parent.glob('*.py'))+list(Path('backend/strategy_lab/dynamic').glob('*.py'))+[Path('backend/strategy_lab/dynamic_search')/p for p in ('space.py','evaluate.py','research.py')]+[Path('backend/strategy_lab/series.py'),Path('backend/strategy_lab/evaluator.py'),Path('backend/strategy_lab/search_cache.py')]
    manifest=dict(protocol=PROTOCOL,space=SPACE,costs={k:v.model_dump(mode='json') for k,v in COSTS.items()},
        history_start=history.start.isoformat(),history_end=history.end.isoformat(),coverage=history.coverage,cache_hashes=history.hashes,
        code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code_paths)},
        windows=[{k:v.isoformat() if hasattr(v,'isoformat') else v for k,v in w.items()} for w in ws])
    manifest['fingerprint']=digest(manifest)
    if (ROOT/'manifest.json').exists() and json.loads((ROOT/'manifest.json').read_text())!=manifest: raise ValueError('Frozen adaptive manifest differs')
    write_json(ROOT/'manifest.json',manifest); checkpoint=Checkpoints(ROOT/'checkpoints.sqlite',manifest['fingerprint'])
    checkpoint.db.execute('CREATE TABLE IF NOT EXISTS phases (cycle INTEGER, phase TEXT, hash TEXT, start TEXT, end TEXT, PRIMARY KEY(cycle,phase,hash))'); checkpoint.db.commit()
    def evaluate(runner,s,a,b,cycle,phase,retain=False):
        h=genome_hash(s); result=checkpoint.get(h,a,b)
        if result is None:
            tick=time.perf_counter(); before=s.model_dump_json(); raw=runner.evaluate(s,a,b)
            if before!=s.model_dump_json(): raise ValueError('Genome mutated')
            result=pack(raw,s,retain); result['seconds']=time.perf_counter()-tick; checkpoint.put(h,a,b,result)
        if retain and 'flows' not in result: raise ValueError('Missing retained forward trades')
        checkpoint.db.execute('INSERT OR IGNORE INTO phases VALUES (?,?,?,?,?)',(cycle,phase,h,a.isoformat(),b.isoformat())); checkpoint.db.commit()
        return result
    timing_path=ROOT/'timing.json'; timings=json.loads(timing_path.read_text()) if timing_path.exists() else {}
    if 'budget' not in timings:
        w=ws[0]; runner=Runner(history.slice(w['search_start'],w['search_end'],strict=True)); pool=generate(500,w['seed'])
        tiny=[]
        for s in pool[:10]: tiny.append((s,evaluate(runner,s,w['search_start'],w['search_start']+timedelta(days=7),0,'TINY')))
        tiny_record=choose([])[0]
        assert tiny_record is None
        # Mechanical end-to-end tiny cycle, no selection-rule changes from outcomes.
        tiny_strong=[]
        for s,r in tiny:
            full=evaluate(runner,s,w['search_start'],w['evaluation_search_end'],0,'TINY_FULL')
            if eligible_original(full):
                ns=[evaluate(runner,n,w['search_start'],w['evaluation_search_end'],0,'TINY_NEIGHBOR')['scenarios']['MAKER_STRESS']['net_expectancy_R'] for n in list(neighbors(s))[:4]]
                tiny_strong.append(dict(hash=genome_hash(s),genome=s.model_dump(mode='json'),result=full,neighbor_expectancies=ns))
        tiny_selected,_=choose(tiny_strong)
        tiny_freeze=dict(hash=tiny_selected['hash'] if tiny_selected else None,genome=tiny_selected['genome'] if tiny_selected else None,budget=10,selection_source='SEARCH_ONLY',used_for_real_selection=False)
        write_json(ROOT/'tiny_freeze.json',tiny_freeze)
        if tiny_selected:
            tiny_forward=Runner(history.slice(w['search_start'],w['forward_end']))
            ts=StrategyV2.model_validate(tiny_selected['genome'])
            evaluate(tiny_forward,ts,w['forward_start'],w['forward_end'],0,'TINY_FORWARD',True)
            del tiny_forward
        # Tiny fixture validates freeze without opening the actual first FORWARD.
        from ..dynamic.fixtures import candles as fixture_candles,definitions
        data,a,b=fixture_candles(); test_runner=Runner(data); fs=definitions()[0]; frozen=fs.model_dump_json(); test_runner.evaluate(fs,a,b); assert fs.model_dump_json()==frozen
        timings['tiny_complete']=True; timings['tiny_budget']=10
        sample=[]
        for i,s in enumerate(pool):
            r=evaluate(runner,s,w['search_start'],w['evaluation_search_end'],0,'BENCHMARK'); sample.append(r['seconds'])
            if (i+1)%100==0: print('90d benchmark',i+1,'/500',flush=True)
        seconds=sum(sample); per=seconds/500
        projection=len(ws)*(10000*7/90+64+8*4)*per
        budget=10000 if projection<=7200 else 5000
        timings.update(benchmark_500_full_90d_seconds=seconds,projected_staged_10000_seconds=projection,budget=budget,budget_reason='Runtime-only frozen rule',benchmark_process_seconds=time.perf_counter()-started)
        write_json(timing_path,timings)
        print('BUDGET FROZEN',json.dumps(timings),flush=True)
    if args.mode=='benchmark': return
    budget=timings['budget']; selections_path=ROOT/'selections.json'; forward_path=ROOT/'forward_results.parquet'; window_path=ROOT/'windows.json'
    selections=json.loads(selections_path.read_text()) if selections_path.exists() else []
    forwards=[json.loads(s) for s in pl.read_parquet(forward_path)['result_json']] if forward_path.exists() else []
    window_reports=json.loads(window_path.read_text()) if window_path.exists() else []
    def save_forward():
        f=pl.DataFrame([dict(index=r['index'],hash=r['hash'] or 'NO_POLICY',result_json=json.dumps(r,separators=(',',':'))) for r in forwards]); tmp=forward_path.with_suffix('.tmp'); f.write_parquet(tmp,compression='zstd'); tmp.replace(forward_path)
    for w in ws:
        wi=w['index']
        if any(r['index']==wi for r in forwards): continue
        runner=Runner(history.slice(w['search_start'],w['search_end'],strict=True))
        selected_record=next((r for r in selections if r['index']==wi),None)
        if selected_record is None:
            pool=generate(budget,w['seed']); screened=[]
            for i,s in enumerate(pool):
                r=evaluate(runner,s,w['search_start'],w['search_start']+timedelta(days=7),wi,'SCREEN')
                if screen_ok(r): screened.append((s,r))
                if (i+1)%1000==0: print('cycle',wi+1,'screen',i+1,'/',budget,flush=True)
            full=[]
            for s,_ in prune(screened,64):
                r=evaluate(runner,s,w['search_start'],w['evaluation_search_end'],wi,'FULL_SEARCH'); full.append((s,r))
            strong=[(s,r) for s,r in full if eligible_original(r)]; neighbor_records=[]
            for s,r in prune(strong,8):
                nresults=[evaluate(runner,n,w['search_start'],w['evaluation_search_end'],wi,'NEIGHBOR') for n in list(neighbors(s))[:4]]
                neighbor_records.append(dict(hash=genome_hash(s),genome=s.model_dump(mode='json'),result=r,
                    neighbor_expectancies=[x['scenarios']['MAKER_STRESS']['net_expectancy_R'] for x in nresults]))
            chosen,count=choose(neighbor_records)
            selected_record=dict(index=wi,seed=w['seed'],budget=budget,search_start=w['search_start'].isoformat(),search_end=w['search_end'].isoformat(),
                evaluation_search_end=w['evaluation_search_end'].isoformat(),forward_start=w['forward_start'].isoformat(),forward_end=w['forward_end'].isoformat(),
                generated=budget,stage1_survivors=len(screened),stage2_evaluated=len(full),stage2_survivors=len(strong),neighbor_parents=len(neighbor_records),eligible=count,
                hash=chosen['hash'] if chosen else None,genome=chosen['genome'] if chosen else None,status='SELECTED' if chosen else 'NO_POLICY',
                search=chosen['result'] if chosen else None,neighbor_survival=chosen['neighbor_survival'] if chosen else None,
                neighbor_median=chosen['neighbor_median'] if chosen else None,neighbor_worst=chosen['neighbor_worst'] if chosen else None)
            selected_record['freeze_hash']=digest(selected_record); selections.append(selected_record); write_json(selections_path,selections)
        # Forward is only constructed/accessed after durable policy freeze.
        if digest({k:v for k,v in selected_record.items() if k!='freeze_hash'})!=selected_record['freeze_hash']:
            raise ValueError('Selection freeze changed')
        search_regime=regime(runner,w['search_start'],w['evaluation_search_end']); del runner
        fr=Runner(history.slice(w['search_start'],w['forward_end']))
        if selected_record['genome']:
            s=StrategyV2.model_validate(selected_record['genome']); assert genome_hash(s)==selected_record['hash']
            r=evaluate(fr,s,w['forward_start'],w['forward_end'],wi,'FORWARD',True)
        else:
            r=dict(scenarios={n:metrics([]) for n in COSTS},exit_counts={},open_positions=0,pending_entries=0,signals=0,invalid_entries=0,flows={n:[] for n in COSTS})
        forwards.append(safe_forward(wi,w['forward_start'],w['forward_end'],r,selected_record['hash']))
        window_reports=[x for x in window_reports if x['index']!=wi]
        window_reports.append(dict(**manifest['windows'][wi],search_regime=search_regime,forward_regime=regime(fr,w['forward_start'],w['forward_end'])))
        write_json(window_path,window_reports)
        save_forward()
        print('CYCLE COMPLETE',wi+1,selected_record['status'],flush=True)
    equity=forward_equity(forwards); maker=[r['summary']['scenarios']['MAKER_STRESS']['net_expectancy_R'] for r in forwards]; taker=[r['summary']['scenarios']['TAKER_STRESS']['net_expectancy_R'] for r in forwards]; known=[v for v in maker if v is not None]
    summary=dict(label=PROTOCOL['label'],cycles=len(forwards),selected_cycles=sum(r['hash'] is not None for r in forwards),no_policy_cycles=sum(r['hash'] is None for r in forwards),
        maker_expectancy_sequence=maker,positive_cycles=sum(v is not None and v>0 for v in maker),negative_cycles=sum(v is not None and v<0 for v in maker),
        taker_positive_cycles=sum(v is not None and v>0 for v in taker),median_cycle_expectancy=median(known) if known else None,worst_cycle_expectancy=min(known) if known else None,
        best_cycle_expectancy=max(known) if known else None,dispersion=pvariance(known) if known else None,positive_cycle_ratio=sum(v is not None and v>0 for v in maker)/len(forwards),equity=equity)
    write_json(ROOT/'adaptive_summary.json',summary); write_json(ROOT/'policy_drift.json',drift(selections))
    # Static comparison only after the entire adaptive sequence has frozen.
    static=load_candidates(); static_records={n:[] for n in static}
    for w in ws:
        runner=Runner(history.slice(w['search_start'],w['forward_end']))
        for n,s in static.items():
            r=evaluate(runner,s,w['forward_start'],w['forward_end'],w['index'],'STATIC_'+n,True)
            static_records[n].append(safe_forward(w['index'],w['forward_start'],w['forward_end'],r,genome_hash(s)))
    comparison={n:dict(hash=genome_hash(static[n]),equity=forward_equity(rs),cycles=[dict(index=r['index'],start=r['start'],end=r['end'],scenarios=r['summary']['scenarios']) for r in rs]) for n,rs in static_records.items()}
    write_json(ROOT/'comparison_static.json',dict(label='SECONDARY DESCRIPTIVE MATCHED-DATE COMPARISON',adaptive=equity,candidates=comparison))
    export=[]
    query='SELECT p.cycle,p.phase,p.hash,r.result FROM phases p JOIN results r ON p.hash=r.hash AND p.start=r.start AND p.end=r.end'
    for cycle,phase,h,blob in checkpoint.db.execute(query):
        r=json.loads(zlib.decompress(blob)); m=r['scenarios']['MAKER_STRESS']
        export.append(dict(cycle=cycle,phase=phase,hash=h,trades=m['trades'],maker_expectancy=m['net_expectancy_R'],maker_total_R=m['net_total_R'],maker_PF=m['profit_factor_net'],max_DD=m['max_drawdown_R']))
    pl.DataFrame(export).write_parquet(ROOT/'search_results.parquet',compression='zstd')
    timings['rolling_process_seconds']=time.perf_counter()-started; write_json(timing_path,timings)
    checks=dict(protocol_fingerprint=manifest['fingerprint'],checkpoint_integrity=checkpoint.db.execute('PRAGMA integrity_check').fetchone()[0],
        completed_unique_evaluations=checkpoint.db.execute('SELECT COUNT(*) FROM results').fetchone()[0],live_writes=False,search_data_strictly_before_T=True,
        forward_genomes_verified=True,search_trades_excluded_from_equity=True)
    write_json(ROOT/'checks.json',checks)
    from .report import report
    report(ROOT,manifest,selections,forwards,window_reports,summary,comparison,timings,checks)
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
