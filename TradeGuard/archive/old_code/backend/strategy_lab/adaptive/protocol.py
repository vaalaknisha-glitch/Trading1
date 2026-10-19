from datetime import timedelta
from statistics import mean,median,pvariance
from ..dynamic_search.space import genome_hash
from ..evaluator import metrics

PROTOCOL=dict(label='ROLLING ADAPTIVE HISTORICAL RESEARCH',lookback_days=90,forward_days=30,step_days=30,warmup_bars=250,
    base_seed=990601,screen_days=7,screen_min_trades=3,screen_min_expectancy=-.5,full_search_cap=64,
    min_trades=60,max_drawdown_R=30,neighbor_parents=8,neighbor_limit=4,min_positive_neighbors=.5,
    ranking=['worst_neighbor_desc','median_neighbor_desc','original_expectancy_desc','drawdown_asc','trades_desc','hash_asc'],
    tiny_budget=10,benchmark_budget=500,preferred_budget=10000,fallback_budget=5000,comfortable_estimated_seconds=7200,
    strict_information_cutoff=True,search_guard_minutes=1,flat_cycle_boundaries=True,
    no_policy='0 trades / 0R; statistical expectancy null; cash cycle return zero',
    family_pruning='round robin entry/stop/trailing groups ordered by sha256 of family key; within family expectancy desc, DD asc, hash asc',
    regime_is_descriptive_only=True,static_comparison='Same exact forward windows and same search-origin warmup; no carry across boundaries')
PROTOCOL['missing_neighbor_expectancy']='Candidate ineligible if any tested neighbor has no closed trades'

def windows(start,end):
    result=[]; t=start+timedelta(days=90)
    while t+timedelta(days=30)<=end:
        result.append(dict(index=len(result),seed=PROTOCOL['base_seed']+len(result),search_start=t-timedelta(days=90),search_end=t,
            forward_start=t,forward_end=t+timedelta(days=30),evaluation_search_end=t-timedelta(minutes=1)))
        t+=timedelta(days=30)
    return result

def eligible_original(r):
    m=r['scenarios']['MAKER_STRESS']
    return m['trades']>=PROTOCOL['min_trades'] and m['net_expectancy_R'] is not None and m['net_expectancy_R']>0 and m['profit_factor_net'] is not None and m['profit_factor_net']>1 and m['max_drawdown_R']<=PROTOCOL['max_drawdown_R']

def choose(records):
    eligible=[]
    for r in records:
        values=r['neighbor_expectancies']
        if not eligible_original(r['result']) or not values or any(v is None for v in values): continue
        survival=sum(v>0 for v in values)/len(values)
        if survival<PROTOCOL['min_positive_neighbors']: continue
        m=r['result']['scenarios']['MAKER_STRESS']
        rank=(-min(values),-median(values),-m['net_expectancy_R'],m['max_drawdown_R'],-m['trades'],r['hash'])
        eligible.append((rank,r|dict(neighbor_survival=survival,neighbor_worst=min(values),neighbor_median=median(values))))
    eligible.sort(key=lambda x:x[0])
    return (eligible[0][1] if eligible else None),len(eligible)

def forward_equity(records):
    if any(r['phase']!='FORWARD' for r in records): raise ValueError('Only FORWARD records may enter equity')
    periods=sorted(records,key=lambda r:r['start'])
    if any(a['end']>b['start'] for a,b in zip(periods,periods[1:])): raise ValueError('Overlapping forward windows')
    return {n:metrics(sorted([t for r in periods for t in r['flows'][n]],key=lambda t:t['exit_at'])) for n in ('GROSS','MAKER_STRESS','TAKER_STRESS')}

def drift(selections):
    from ..dynamic_search.research import family
    from ..dynamic.models import StrategyV2
    rows=[]; transitions=[]
    for s in selections:
        if not s['genome']: rows.append(dict(index=s['index'],hash=None)); continue
        obj=StrategyV2.model_validate(s['genome']); f=family(obj); m=obj.management_policy
        rows.append(dict(index=s['index'],hash=s['hash'],direction=obj.direction,**f,
            partial_rules=[p.model_dump(mode='json') for p in m.partials],time_stop=m.max_bars,
            management_family=(f['be'],f['trail'],f['partial'],f['time'])))
    for a,b in zip(rows,rows[1:]):
        active=bool(a['hash'] and b['hash'])
        transitions.append(dict(from_index=a['index'],to_index=b['index'],both_active=active,
            exact_same=active and a['hash']==b['hash'],
            **{k+'_same':active and a[k]==b[k] for k in ('entry','stop','management_family')},
            selection_changed=a['hash']!=b['hash']))
    return dict(cycles=rows,transitions=transitions,selection_changes=sum(t['selection_changed'] for t in transitions),
        transition_count=len(transitions),both_active_transitions=sum(t['both_active'] for t in transitions),
        **{k:sum(t[k] for t in transitions) for k in ('exact_same','entry_same','stop_same','management_family_same')})
