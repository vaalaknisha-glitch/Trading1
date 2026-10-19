"""Run ONLY exact stored FULL_SEARCH candidates on their paired forward window."""
import hashlib
import json
import sqlite3
import time
import zlib
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import polars as pl

from ..adaptive.data import History
from ..adaptive.engine import pack, prune
from ..adaptive.protocol import eligible_original
from ..dynamic.models import StrategyV2
from ..dynamic_search.evaluate import Runner
from ..dynamic_search.research import Checkpoints, family, write_json
from ..dynamic_search.space import generate, neighbors, genome_hash, digest
from .stats import describe, spearman, search_order, quantiles, forward_rank, gap, known

SOURCE = Path('data/strategy_lab/adaptive/9f_a')
OUTPUT = Path('data/strategy_lab/adaptive/9f_b')


def load_source():
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    assert digest({k:v for k,v in manifest.items() if k != 'fingerprint'}) == manifest['fingerprint']
    for group in ('code_hashes', 'cache_hashes'):
        for path, h in manifest[group].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    db = sqlite3.connect('file:'+str((SOURCE/'checkpoints.sqlite').resolve()).replace('\\','/')+'?mode=ro', uri=True)
    return manifest, db


def stored(db, h, start, end):
    row = db.execute('SELECT result FROM results WHERE hash=? AND start=? AND end=?', (h,start,end)).fetchone()
    return json.loads(zlib.decompress(row[0])) if row else None


def restore_cycle(db, w):
    """Reconstruct original seeded objects, admitting only already persisted hashes.

    This repeats serialization of the SAME frozen random stream, not a new search.
    No screening/evaluation/mutation or new candidate is admitted.
    """
    hashes = {r[0] for r in db.execute("SELECT hash FROM phases WHERE cycle=? AND phase='FULL_SEARCH'", (w['index'],))}
    screened = {r[0] for r in db.execute("SELECT hash FROM phases WHERE cycle=? AND phase='SCREEN'", (w['index'],))}
    pool = generate(10000, w['seed'])
    assert {genome_hash(s) for s in pool} == screened
    selected = [s for s in pool if genome_hash(s) in hashes]
    assert len(selected) == len(hashes) == 64
    full = [(s, stored(db, genome_hash(s), w['search_start'], w['evaluation_search_end'])) for s in selected]
    assert all(r is not None for _, r in full)
    neighbor_values = {}
    for s, _ in prune([(s,r) for s,r in full if eligible_original(r)], 8):
        ns = list(neighbors(s))[:4]  # Recover original links; never evaluate neighbors.
        values = []
        for n in ns:
            h = genome_hash(n)
            assert db.execute("SELECT 1 FROM phases WHERE cycle=? AND phase='NEIGHBOR' AND hash=?", (w['index'],h)).fetchone()
            values.append(stored(db,h,w['search_start'],w['evaluation_search_end'])['scenarios']['MAKER_STRESS']['net_expectancy_R'])
        neighbor_values[genome_hash(s)] = values
    return full, neighbor_values


def search_row(s, result, w, ns):
    m = result['scenarios']['MAKER_STRESS']; f = family(s)
    tested = ns is not None and len(ns)>0 and all(known(v) for v in ns)
    return dict(cycle=w['index'], hash=genome_hash(s), genome_json=s.model_dump_json(),
        search_start=w['search_start'], search_end=w['evaluation_search_end'],
        forward_start=w['forward_start'], forward_end=w['forward_end'],
        search_trades=m['trades'], search_expectancy=m['net_expectancy_R'], original_expectancy=m['net_expectancy_R'],
        search_PF=m['profit_factor_net'], search_total_R=m['net_total_R'], search_DD=m['max_drawdown_R'],
        search_loss_streak=m['max_consecutive_losses'], search_trade_frequency=m['trades']/90,
        neighbor_count=len(ns) if ns is not None else None,
        neighbor_survival=sum(v>0 for v in ns)/len(ns) if tested else None,
        neighbor_worst=min(ns) if tested else None, neighbor_median=median(ns) if tested else None,
        direction=s.direction, entry_family=f['entry'], stop_family=f['stop'], target_family=s.profit_policy.kind,
        management_family='/'.join(f[k] for k in ('be','trail','partial','time')))


def evaluate_forward(runner, s, row):
    assert genome_hash(s) == row['hash']
    before = s.model_dump_json()
    a,b = (datetime.fromisoformat(row[k]) for k in ('forward_start','forward_end'))
    result = pack(runner.evaluate(s,a,b),s)
    assert s.model_dump_json() == before
    return result


def add_forward(row, result, source, seconds=0):
    m = result['scenarios']['MAKER_STRESS']
    return row | dict(forward_trades=m['trades'], forward_expectancy=m['net_expectancy_R'],
        forward_PF=m['profit_factor_net'], forward_total_R=m['net_total_R'], forward_DD=m['max_drawdown_R'],
        forward_win_rate=m['win_rate'], gross_expectancy=result['scenarios']['GROSS']['net_expectancy_R'],
        taker_expectancy=result['scenarios']['TAKER_STRESS']['net_expectancy_R'],
        forward_result_json=json.dumps(result,allow_nan=False), result_source=source, evaluation_seconds=seconds)


def analyze(rows, selections):
    groups = {i:[r for r in rows if r['cycle']==i] for i in range(10)}
    keys = ['search_expectancy','search_PF','search_total_R','search_DD','search_trades','neighbor_survival','neighbor_worst','neighbor_median']
    correlations = {k:dict(pooled=spearman([(r[k],r['forward_expectancy']) for r in rows]),
        per_cycle={i:spearman([(r[k],r['forward_expectancy']) for r in rs]) for i,rs in groups.items()}) for k in keys}
    qa = {}
    for k in ('search_expectancy','neighbor_worst','neighbor_median'):
        pools={n:[] for n in ('bottom','middle','top')}; per={}
        for i,rs in groups.items():
            q=quantiles(rs,k); per[i]={n:describe([r['forward_expectancy'] for r in vs]) for n,vs in q.items()}
            for n,vs in q.items(): pools[n].extend(vs)
        qa[k]=dict(pooled={n:describe([r['forward_expectancy'] for r in vs]) for n,vs in pools.items()},per_cycle=per)
    selected=[]; topk={}; curse=[]; context=[]
    for i,rs in groups.items():
        h=selections[i]['hash']; r=next(r for r in rs if r['hash']==h); ordered=search_order(rs)
        selected.append(dict(cycle=i+1,hash=h,actual_selection_rank=1,search_expectancy_rank=ordered.index(r)+1,**forward_rank(rs,h)))
        top=ordered[:5]; gaps=[gap(x['search_expectancy'],x['forward_expectancy']) for x in top]
        curse.append(dict(cycle=i+1,selected_search=r['search_expectancy'],selected_forward=r['forward_expectancy'],
            selected_gap=gap(r['search_expectancy'],r['forward_expectancy']),
            top5_search=describe([x['search_expectancy'] for x in top]),top5_forward=describe([x['forward_expectancy'] for x in top]),
            top5_gap=describe(gaps)['mean']))
        context.append(dict(cycle=i+1,screened=10000,full_evaluated=len(rs),search_positive=sum(known(x['search_expectancy']) and x['search_expectancy']>0 for x in rs),
            best_search=ordered[0]['search_expectancy'],median_search=describe([x['search_expectancy'] for x in rs])['median'],
            selected_forward=r['forward_expectancy'],median_forward=describe([x['forward_expectancy'] for x in rs])['median']))
    for k in (1,3,5,10,'ALL'):
        per={i:search_order(rs)[:k] if isinstance(k,int) else rs for i,rs in groups.items()}
        topk[str(k)]=dict(pooled=describe([r['forward_expectancy'] for rs in per.values() for r in rs]),
            per_cycle={i:describe([r['forward_expectancy'] for r in rs]) for i,rs in per.items()})
    robustness={}
    for name,lo,hi in [('<50%',0,.5),('50-74.99%',.5,.75),('75-99.99%',.75,1),('100%',1,1.01)]:
        robustness[name]=describe([r['forward_expectancy'] for r in rows if known(r['neighbor_survival']) and lo<=r['neighbor_survival']<hi])
    robustness['UNTESTED_OR_MISSING']=describe([r['forward_expectancy'] for r in rows if not known(r['neighbor_survival'])])
    samples={name:describe([r['forward_expectancy'] for r in rows if lo<=r['search_trades']<hi]) for name,lo,hi in [('<60',0,60),('60-99',60,100),('100-149',100,150),('150+',150,float('inf'))]}
    persistence={}
    for k in ('entry_family','stop_family','management_family','hash'):
        buckets={name:[] for name in ('first_cycle','present_previous','absent_previous')}; detail={}
        for i,rs in groups.items():
            previous={r[k] for r in groups.get(i-1,[])}
            for r in rs:
                name='first_cycle' if i==0 else 'present_previous' if r[k] in previous else 'absent_previous'
                buckets[name].append(r['forward_expectancy'])
                detail.setdefault(r[k],[]).append(r['forward_expectancy'])
        persistence[k]=dict(persistence={n:describe(v) for n,v in buckets.items()},families={n:describe(v) for n,v in detail.items()})
    return {'correlations.json':correlations,'quantile_analysis.json':qa,'selected_rank.json':selected,
        'topk_analysis.json':dict(ranking='SEARCH maker expectancy descending; hash tie-break. Diagnostic only, NOT the 9F-A lexicographic selector.',groups=topk),
        'robustness_analysis.json':dict(neighbors=robustness,search_sample_size=samples),
        'family_persistence.json':persistence,
        'winner_curse.json':dict(cycles=curse,selected_gap=describe([r['selected_gap'] for r in curse]),top5_gap=describe([r['top5_gap'] for r in curse]),multiple_testing=context)}


def main():
    started=time.perf_counter(); manifest,db=load_source(); OUTPUT.mkdir(parents=True,exist_ok=True)
    source_files=[SOURCE/n for n in ('manifest.json','checkpoints.sqlite','selections.json','search_results.parquet','forward_results.parquet')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    audit=dict(source_fingerprint=manifest['fingerprint'],source_hashes=hashes,windows=manifest['windows'],
        costs=manifest['costs'],quantiles='fixed terciles within cycle; average tied ranks; minimum 3 available',
        topk=[1,3,5,10,'ALL'],topk_ranking='search maker expectancy descending; hash ascending ties',
        code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    audit['fingerprint']=digest(audit)
    if (OUTPUT/'manifest.json').exists():assert json.loads((OUTPUT/'manifest.json').read_text())==audit
    else:write_json(OUTPUT/'manifest.json',audit)
    cp=Checkpoints(OUTPUT/'checkpoints.sqlite',audit['fingerprint'])
    history=None; rows=[]; selections=json.loads((SOURCE/'selections.json').read_text())
    for w in manifest['windows']:
        full,ns=restore_cycle(db,w); runner=None
        for s,result in full:
            h=genome_hash(s); row=search_row(s,result,w,ns.get(h)); a,b=[datetime.fromisoformat(w[k]) for k in ('forward_start','forward_end')]
            saved=cp.get(h,a,b)
            if saved is None:
                fr=stored(db,h,w['forward_start'],w['forward_end']); source='9F-A'; seconds=0
                if fr is None:
                    if history is None:history=History()
                    if runner is None:runner=Runner(history.slice(datetime.fromisoformat(w['search_start']),b))
                    tick=time.perf_counter();fr=evaluate_forward(runner,s,row);seconds=time.perf_counter()-tick;source='9F-B_NEW'
                saved=add_forward(row,fr,source,seconds);cp.put(h,a,b,saved)
            assert all(saved[k]==v for k,v in row.items())
            rows.append(saved)
        frame=pl.DataFrame(rows,infer_schema_length=None);tmp=OUTPUT/'candidate_forward_results.tmp';frame.write_parquet(tmp);tmp.replace(OUTPUT/'candidate_forward_results.parquet')
        print('AUDIT cycle',w['index']+1,'complete;',len(rows),'observations',flush=True)
        del runner
    outputs=analyze(rows,selections)
    for n,obj in outputs.items():write_json(OUTPUT/n,obj)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    checks=dict(observations=len(rows),new_forward_evaluations=sum(r['result_source']=='9F-B_NEW' for r in rows),
        reused_9fa=sum(r['result_source']=='9F-A' for r in rows),source_files_unchanged=True,windows_unchanged=True,
        candidate_hashes_verified=True,search_evaluations=0,new_candidates_admitted=0,neighbor_evaluations=0,
        strategy_outputs_generated=False,live_modules_used=False,checkpoint_integrity=cp.db.execute('pragma integrity_check').fetchone()[0],
        runtime_seconds=time.perf_counter()-started,evaluation_seconds=sum(r['evaluation_seconds'] for r in rows))
    write_json(OUTPUT/'checks.json',checks)
    report='# 9F-B — SEARCH to next FORWARD audit\n\nDiagnostics only. No new strategy or selector.\n\n'
    report+='Original objects reconstructed from frozen seeds and restricted to stored FULL_SEARCH hashes. No SEARCH rerun. Untested neighbors remain null. Top-K uses SEARCH expectancy, not the original neighbor-based lexicographic selector.\n\n'
    for n,obj in outputs.items():report+='## '+n+'\n\n```json\n'+json.dumps(obj,indent=2)+'\n```\n\n'
    report+='## Limitations\n\n640 observations are not independent: 10 shared forward periods, overlapping SEARCH windows, correlated families and preselection from 10000 screened candidates. Neighbor coverage is missing non-randomly (only original shortlisted parents); correlations use available pairs. Terciles keep ties together, so sizes can differ. Undefined/no-trade metrics stay null. No causal or statistical-significance claim. Flat boundaries and unchanged simulator/cost limitations from 9F-A apply. Family persistence is presence in the previous full-candidate set, not proof of stability. No parameters were changed.\n'
    (OUTPUT/'report.md').write_text(report,encoding='utf-8')
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
