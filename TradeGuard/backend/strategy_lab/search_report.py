"""Transparent pruning, descriptive cost survival, Pareto and diversity."""
from .search_space import SL, TP


def stage1_reasons(result, config):
    m = result['scenarios']['C_MAKER_STRESS']
    reasons = []
    if m['trades'] < config.stage1_min_trades:
        reasons.append('VERY_LOW_SAMPLE')
    if m['net_expectancy_R'] is None or m['net_expectancy_R'] < config.stage1_min_expectancy:
        reasons.append('NEGATIVE_EXPECTANCY')
    if m['max_drawdown_R'] > config.stage1_max_drawdown:
        reasons.append('DRAWDOWN')
    return reasons


def classify(result, config):
    scenarios = result['scenarios']
    def positive(name):
        return (scenarios[name]['net_expectancy_R'] or 0) > 0
    label = ('TAKER_SURVIVES' if positive('E_TAKER_STRESS') else
             'MAKER_SURVIVES' if positive('C_MAKER_STRESS') else
             'GROSS_ONLY' if positive('A_GROSS') else 'NO_POSITIVE_SCENARIO')
    low = scenarios['A_GROSS']['trades'] < config.min_trades
    eligible = not low and (not config.require_taker_positive or positive('E_TAKER_STRESS'))
    return dict(cost_survival=label, sample_status='LOW_SAMPLE' if low else 'SUFFICIENT_SAMPLE', frontier_eligible=eligible)


def coordinates(row):
    m = row['result']['scenarios']['C_MAKER_STRESS']
    pf = m['profit_factor_net']
    if pf is None:
        pf = float('inf') if m['wins'] and not m['losses'] else 0
    return (m['net_expectancy_R'] if m['net_expectancy_R'] is not None else -float('inf'),
            pf, -m['max_drawdown_R'], m['trades'])


def dominates(a, b):
    x, y = coordinates(a), coordinates(b)
    return all(i >= j for i, j in zip(x, y)) and any(i > j for i, j in zip(x, y))


def pareto(rows):
    # Directions are separate research experiments, never force mirrored rankings.
    eligible = [r for r in rows if r['classification']['frontier_eligible']]
    frontier = []
    for row in sorted(eligible, key=lambda r: r['hash']):
        peers = [p for p in frontier if p['strategy']['direction'] == row['strategy']['direction']]
        if any(dominates(p, row) for p in peers):
            continue
        frontier = [p for p in frontier if p not in peers or not dominates(row, p)]
        frontier.append(row)
    return frontier


def diversity_key(row):
    s = row['strategy']
    families = []
    for c in s['conditions']:
        right = c['right_source']
        families.append((c['indicator'] or c['left_source'], c['timeframe'],
                         right['indicator'] if right else 'constant',
                         right['timeframe'] if right else '', bool(right and right['shift']),
                         c['operator'].startswith('CROSS')))
    # Thresholds inside a family deliberately collapse; adjacent exit-grid pairs
    # share a neighborhood. This is selection diversity, not robustness evidence.
    return (s['direction'], s['entry_timeframe'], s['context_timeframe'], tuple(sorted(families)),
            SL.index(s['stop_loss_percent'])//2, TP.index(s['take_profit_percent'])//2)


def diverse(frontier, limit=50):
    ordered = sorted(frontier, key=lambda r: (-coordinates(r)[0], -coordinates(r)[1],
                                             -coordinates(r)[2], -coordinates(r)[3], r['hash']))
    seen, groups = set(), {'LONG': [], 'SHORT': []}
    for row in ordered:
        key = diversity_key(row)
        if key not in seen:
            seen.add(key)
            groups[row['strategy']['direction']].append(row)
    result = []
    while any(groups.values()) and len(result) < limit:
        for direction in ('LONG', 'SHORT'):
            if groups[direction] and len(result) < limit:
                result.append(groups[direction].pop(0))
    return result


def counts(rows):
    out = dict(stage2_evaluated=len(rows), low_sample=0, gross_positive=0, maker_survives=0, taker_survives=0)
    for row in rows:
        out['low_sample'] += row['classification']['sample_status'] == 'LOW_SAMPLE'
        for key, name in [('gross_positive', 'A_GROSS'), ('maker_survives', 'C_MAKER_STRESS'), ('taker_survives', 'E_TAKER_STRESS')]:
            out[key] += (row['result']['scenarios'][name]['net_expectancy_R'] or 0) > 0
    return out
