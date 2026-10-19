import json

def report(root,manifest,selections,forwards,windows,summary,comparison,timing,checks):
    f=lambda x:'—' if x is None else f'{x:.5f}'
    lines=['# 9F-A — ROLLING ADAPTIVE HISTORICAL RESEARCH','',
        'Research only; not pristine untouched OOS. No live adaptation, DCA, orders or production approval.','',
        '## Frozen protocol','',f"Fingerprint: `{manifest['fingerprint']}`",'',json.dumps(manifest['protocol'],indent=2),'',
        f"History: {manifest['history_start']} → {manifest['history_end']}. Full forward cycles end at {windows[-1]['forward_end']}; final extra minute is not a new cycle.",
        '', '## Rolling selections and outcomes','',
        '| Cycle | SEARCH | FORWARD | Seed | Generated | Screen pass | Full search / pass | Eligible | Selected | SEARCH N / E / PF / DD | Neighbor survival / worst / median | FORWARD N / total R / E / PF / DD |',
        '|---|---|---|---:|---:|---:|---|---:|---|---|---|---|']
    for s in selections:
        r=next(x for x in forwards if x['index']==s['index']); m=r['summary']['scenarios']['MAKER_STRESS']; sm=s['search']['scenarios']['MAKER_STRESS'] if s['search'] else None
        search=' / '.join(f(sm[k]) for k in ['trades','net_expectancy_R','profit_factor_net','max_drawdown_R']) if sm else 'NO_POLICY'
        neigh=' / '.join(f(s[k]) for k in ['neighbor_survival','neighbor_worst','neighbor_median'])
        fw=' / '.join(f(m[k]) for k in ['trades','net_total_R','net_expectancy_R','profit_factor_net','max_drawdown_R'])
        lines.append(f"| {s['index']+1} | {s['search_start']} → {s['search_end']} | {s['forward_start']} → {s['forward_end']} | {s['seed']} | {s['generated']} | {s['stage1_survivors']} | {s['stage2_evaluated']} / {s['stage2_survivors']} | {s['eligible']} | {(s['hash'] or 'NO_POLICY')[:12]} | {search} | {neigh} | {fw} |")
    lines+=['','## Selected complete policies','',json.dumps([dict(cycle=s['index']+1,hash=s['hash'],genome=s['genome']) for s in selections],indent=2),
        '', '## Chronological forward-only results','',json.dumps(summary,indent=2),
        '', '## Matched static comparison','', '| Policy | Maker trades | Maker total R | Maker expectancy | Maker PF | Maker max DD |','|---|---:|---:|---:|---:|---:|']
    for name,m in [('ADAPTIVE',summary['equity']['MAKER_STRESS'])]+[(n,v['equity']['MAKER_STRESS']) for n,v in comparison.items()]:
        lines.append('| '+name+' | '+' | '.join(f(m[k]) for k in ['trades','net_total_R','net_expectancy_R','profit_factor_net','max_drawdown_R'])+' |')
    lines+=['','## Policy drift / persistence','',(root/'policy_drift.json').read_text(),'', '## Descriptive regime drift','',json.dumps(windows,indent=2),
        '', '## Timing / checks','',json.dumps(timing,indent=2),'',json.dumps(checks,indent=2),'',
        '## Limitations','',
        'Some dates and policy space were studied previously: these are historical research results, not pristine OOS. One symbol, multiple comparisons, finite pool, 64 full-search parents and up to eight neighbor-tested parents per cycle. Family pruning uses a frozen hashed order; only up to four one-parameter neighbors per parent. No family expansion or tuning after outcomes.', '',
        'SEARCH data are physically restricted to candle closes < T. The final one-minute bar closing exactly at T is excluded from SEARCH evaluation. Its close can be available for normal execution at T in the frozen FORWARD policy, but never contributes to policy selection. Each SEARCH has 250-bar warmup per timeframe; its FORWARD retains that history.', '',
        'Cycles start flat, positions are not forcibly closed by a new execution rule. Boundary open positions are retained in checkpoints and counted, but excluded from closed-trade equity. Hence this is not a continuous capital/mark-to-market simulation. Costs use unchanged reference-price per-fill overlays; no queue/fill probability, funding cashflows, or sub-minute path. Exit-bar MFE/MAE are lower bounds. Confirmed structural swings are historical levels, not live liquidity zones.', '',
        'NO_POLICY returns zero trades and zero R; statistical expectancy remains null. Median/worst/best/dispersion use defined expectancy cycles; positive-cycle ratio includes all cycles. Static comparisons use exactly matching dates and warmup origins, with the same flat boundaries. Regime descriptors do not select policies.']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
