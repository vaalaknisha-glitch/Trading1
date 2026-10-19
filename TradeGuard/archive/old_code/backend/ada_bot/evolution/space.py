"""Deterministic variable-length boolean strategies, mutation and Pareto survival."""
import copy
import random
import numpy as np
from ..night_search import digest

SPACE = {
    'seed': 101101, 'version': 'ADA_EVOLUTION_V1',
    'threshold_quantiles': [.05, .10, .20, .35, .50, .65, .80, .90, .95],
    'operators': ['GT', 'LT', 'CROSS_UP', 'CROSS_DOWN'],
    'stop_kind': ['ATR', 'PERCENT', 'STRUCTURE', 'HYBRID'],
    'stop_atr': [.5, 1., 1.5, 2., 3., 4., 6., 8., 12.],
    'stop_percent': [.2, .4, .6, 1., 2., 3., 5., 8.],
    'target_kind': ['NONE', 'R', 'ATR', 'PERCENT'],
    'target_value': [.5, 1., 1.5, 2., 3., 5., 8.],
    'trail_kind': ['NONE', 'ATR', 'EMA20', 'STRUCTURE'],
    'trail_atr': [.5, 1., 1.5, 2., 3., 5., 8.],
    'activation_r': [0., .5, 1., 2., 3.],
    'breakeven_r': [None, .5, 1., 2., 3.],
    'max_minutes': [None, 30, 60, 120, 240, 360, 720, 1440],
    'cooldown_minutes': [0, 5, 15, 30, 60],
    'population': 64, 'batch': 32, 'fresh_probability': .30,
    'selection': 'Pareto: worst-search-quarter net bps, drawdown, mean holding time; low-count strategies deprioritized',
    'costs': {'fee_each': .0005, 'slip_each': .0002, 'spread': .0002},
    'split': 'first 80% adaptive SEARCH, divided into four quarters; final 20% sealed until explicit FINISH',
    'sizing': 'constant entry notional; no leverage/account simulation',
}


def thresholds(x, names, end):
    result = {}
    for j, name in enumerate(names):
        values = x[:end, j]; values = values[np.isfinite(values)]
        if len(values) < 100 or np.ptp(values) == 0:
            continue
        levels = list(np.quantile(values, SPACE['threshold_quantiles']))
        if name.endswith('_rsi'): levels += [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]
        if name.endswith('_adx'): levels += [10, 15, 20, 25, 30, 40, 50, 60]
        if '_rvol_' in name: levels += [.5, 1, 1.5, 2, 3, 5, 8]
        levels += [0.]
        result[name] = sorted(set(float(v) for v in levels))
    return result


def atom(rng, levels):
    feature = rng.choice(list(levels))
    return dict(feature=feature, op=rng.choice(SPACE['operators']), value=rng.choice(levels[feature]))


def length(rng, continuation=.4):
    n = 1
    while rng.random() < continuation:
        n += 1
    return n


def rules(rng, levels):
    return [[atom(rng, levels) for _ in range(length(rng))] for _ in range(length(rng, .15))]


def canonical(genome):
    g = copy.deepcopy(genome)
    for key in ('entry', 'exit'):
        groups = {}
        for group in g[key]:
            atoms = {digest(a): a for a in group}
            group = sorted(atoms.values(), key=lambda a: (a['feature'], a['op'], a['value']))
            if group: groups[digest(group)] = group
        g[key] = sorted(groups.values(), key=digest)
    return g


def propose(index, levels, parents):
    rng = random.Random(SPACE['seed']+index)
    keys = ['stop_kind', 'stop_atr', 'stop_percent', 'target_kind', 'target_value', 'trail_kind',
            'trail_atr', 'activation_r', 'breakeven_r', 'max_minutes', 'cooldown_minutes']
    if not parents or rng.random() < SPACE['fresh_probability']:
        g = {key: rng.choice(SPACE[key]) for key in keys}
        g.update(entry=rules(rng, levels), exit=rules(rng, levels) if rng.random() < .6 else [])
    else:
        g = copy.deepcopy(rng.choice(parents)['genome'])
        for _ in range(length(rng, .4)):
            action = rng.randrange(6)
            which = rng.choice(['entry', 'exit'])
            if action == 0:
                key = rng.choice(keys); g[key] = rng.choice(SPACE[key])
            elif action == 1:
                if g[which]: rng.choice(g[which]).append(atom(rng, levels))
                else: g[which] = rules(rng, levels)
            elif action == 2:
                if g[which]:
                    group = rng.choice(g[which])
                    if len(group) > 1: group.pop(rng.randrange(len(group)))
                    elif which == 'exit' or len(g[which]) > 1: g[which].remove(group)
            elif action == 3:
                if g[which]:
                    group = rng.choice(g[which]); group[rng.randrange(len(group))] = atom(rng, levels)
            elif action == 4:
                g[which].append([atom(rng, levels)])
            else:
                # Crossover combines independently evaluated entry and management ideas.
                other = rng.choice(parents)['genome']
                g[which] = copy.deepcopy(other[which])
    return canonical(g)


def rule_mask(x, names, groups, times=None):
    """OR of AND groups. Missing never satisfies an atom, including LT."""
    result = np.zeros(len(x), dtype=bool)
    lookup = {name: j for j, name in enumerate(names)}
    for group in groups:
        mask = np.ones(len(x), dtype=bool)
        for a in group:
            v = x[:, lookup[a['feature']]]; finite = np.isfinite(v)
            if a['op'] == 'GT': match = finite & (v > a['value'])
            elif a['op'] == 'LT': match = finite & (v < a['value'])
            else:
                old = np.r_[np.nan, v[:-1]]
                match = finite & np.isfinite(old) & (((old <= a['value']) & (v > a['value']))
                    if a['op'] == 'CROSS_UP' else ((old >= a['value']) & (v < a['value'])))
                if times is not None:
                    tf = a['feature'].split('_')[1]
                    seconds = {'5m': 300, '15m': 900, '1h': 3600}[tf]
                    match &= (times % seconds == 0)
            mask &= match
        if group: result |= mask
    return result


def objectives(item):
    folds = item['folds']
    enough = all(f['closed_trades'] >= 20 for f in folds)
    rate = min(f['net_bps_per_closed_trade'] if f['net_bps_per_closed_trade'] is not None else -1e6 for f in folds)
    dd = max(f['mark_drawdown_pct'] for f in folds)
    duration = max(f['mean_hold_hours'] if f['mean_hold_hours'] is not None else 1e6 for f in folds)
    return (int(enough), rate, -dd, -duration)


def survivors(items, count=None):
    count = count or SPACE['population']
    pool = sorted({item['hash']: item for item in items}.values(), key=lambda item: item['hash'])
    selected = []
    while pool and len(selected) < count:
        # Prioritize evidence count before Pareto profit/drawdown/duration objectives.
        quality = max(objectives(item)[0] for item in pool)
        eligible = [item for item in pool if objectives(item)[0] == quality]
        front = []
        for item in eligible:
            a = objectives(item)[1:]
            if not any(all(bv >= av for bv, av in zip(objectives(other)[1:], a)) and
                       any(bv > av for bv, av in zip(objectives(other)[1:], a)) for other in eligible):
                front.append(item)
        front.sort(key=lambda item: (objectives(item)[1:], item['hash']), reverse=True)
        selected.extend(front[:count-len(selected)])
        gone = {item['hash'] for item in front}
        pool = [item for item in pool if item['hash'] not in gone]
    return selected
