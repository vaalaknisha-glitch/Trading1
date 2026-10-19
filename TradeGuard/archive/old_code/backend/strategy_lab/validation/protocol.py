"""Predeclared selection and one-factor diagnostics; no optimization."""
from copy import deepcopy
from statistics import median
from ..models import StrategyDefinition
from ..search_space import SL, TP, RSI, ADX, VOLUME, ATR, WIDTH, SPACE, strategy_hash, SCENARIOS
from ..evaluator import metrics, trade_costs

SEARCH_FINGERPRINT = '29d309e647815530380a1b0f5aeb09f3da6e199944606490d79fd3b26650f179'
RANGES = {
    'TRAIN': ('2026-02-24T00:20:00Z', '2026-05-25T00:20:00Z'),
    'VALIDATION': ('2026-05-25T00:20:00Z', '2026-07-24T00:20:00Z'),
    'FINAL_TEST': ('2026-07-24T00:20:00Z', '2026-09-22T00:20:00Z'),
}
PROTOCOL = dict(version=1, shortlist_count=50, ranges=RANGES, symbol='ADAUSDT',
    warmup_bars=250, minimum_validation_trades=30,
    survivor_rules=['VALIDATION trades >=30', 'TRAIN C_MAKER_STRESS expectancy >0',
                    'VALIDATION C_MAKER_STRESS expectancy >0', 'TRAIN C_MAKER_STRESS PF >1',
                    'VALIDATION C_MAKER_STRESS PF >1'], undefined_pf='fails numeric >1 criterion',
    neighbor_rule='One factor, immediate lower/upper point of original 9B grid only',
    max_neighbors_per_parent=12, neighbor_survival='TRAIN and VALIDATION maker-stress expectancy >0',
    robustness={'FRAGILE': '[0,0.4)', 'MIXED': '[0.4,0.7)', 'ROBUST': '[0.7,1]'},
    final_eligibility='All original survivors, regardless of neighbor label; never substitute a neighbor',
    periods_reset_positions=True, combined='Chronologically concatenate CLOSED original trades; reprice with unchanged costs',
    final_low_sample_flag=30, ranking=None)


def positive(result, scenario):
    value = result['scenarios'][scenario]['net_expectancy_R']
    return value is not None and value > 0


def validation_flags(result):
    return {'LOW_OOS_SAMPLE': result['scenarios']['A_GROSS']['trades'] < 30,
            **{'VALIDATION_'+label+'_SURVIVES': positive(result, scenario) for label, scenario in
               [('GROSS', 'A_GROSS'), ('MAKER', 'C_MAKER_STRESS'), ('TAKER', 'E_TAKER_STRESS')]}}


def survivor(train, validation):
    if validation_flags(validation)['LOW_OOS_SAMPLE']:
        return False
    for result in (train, validation):
        m = result['scenarios']['C_MAKER_STRESS']
        if not positive(result, 'C_MAKER_STRESS') or m['profit_factor_net'] is None or m['profit_factor_net'] <= 1:
            return False
    return True


def adjacent(grid, value):
    index = list(grid).index(value)
    return [grid[i] for i in (index-1, index+1) if 0 <= i < len(grid)]


def make_neighbors(original):
    """No family/TF/direction substitutions; adjacent EMA pairs change one period."""
    base = original.model_dump(mode='json')
    variants = []
    def add(path, value):
        obj = deepcopy(base)
        target = obj
        for part in path[:-1]:
            target = target[part]
        old = target[path[-1]]
        target[path[-1]] = value
        s = StrategyDefinition.model_validate(obj)
        identity = strategy_hash(s)
        s = s.model_copy(update={'id': identity, 'name': f'DIAGNOSTIC neighbor of {original.id[:12]}'})
        variants.append(dict(hash=identity, strategy=s.model_dump(mode='json'),
                             change=dict(path=path, before=old, after=value)))
    for name, grid in [('stop_loss_percent', SL), ('take_profit_percent', TP)]:
        for value in adjacent(grid, base[name]):
            add([name], value)
    for i, c in enumerate(original.conditions):
        grid = {'RSI': RSI[original.direction], 'ADX': ADX, 'VOLUME_SPIKE': VOLUME,
                'ATR_PERCENT': ATR, 'BOLLINGER_BAND_WIDTH': WIDTH}.get(c.indicator)
        if grid and c.value is not None:
            for value in adjacent(grid, c.value):
                add(['conditions', i, 'value'], value)
        if c.indicator == 'EMA' and c.right_source and c.right_source.indicator == 'EMA':
            pair = (int(c.parameters['period']), int(c.right_source.parameters['period']))
            for other in adjacent(SPACE['ema_pairs'], pair):
                if other[0] != pair[0]:
                    assert other[1] == pair[1]
                    add(['conditions', i, 'parameters', 'period'], other[0])
                else:
                    add(['conditions', i, 'right_source', 'parameters', 'period'], other[1])
    unique = {v['hash']: v for v in variants}
    assert original.id not in unique
    assert len(unique) <= PROTOCOL['max_neighbors_per_parent']
    return [unique[k] for k in sorted(unique)]


def robustness(pairs):
    count = len(pairs)
    both = sum(positive(p['TRAIN'], 'C_MAKER_STRESS') and positive(p['VALIDATION'], 'C_MAKER_STRESS') for p in pairs)
    ratio = both/count if count else None
    result = dict(neighbor_count=count, both_positive=both, parameter_survival_ratio=ratio,
        label='UNAVAILABLE' if ratio is None else 'FRAGILE' if ratio < .4 else 'MIXED' if ratio < .7 else 'ROBUST')
    for period in ('TRAIN', 'VALIDATION'):
        values = [p[period]['scenarios']['C_MAKER_STRESS']['net_expectancy_R'] for p in pairs]
        defined = [v for v in values if v is not None]
        result[period] = dict(positive=sum(v > 0 for v in defined), undefined=count-len(defined),
            median_expectancy_R=median(defined) if defined else None,
            worst_expectancy_R=min(defined) if len(defined) == count and count else None)
    return result


def stability(periods, label):
    return {'3_PERIOD_MAKER_POSITIVE': all(positive(periods[p], 'C_MAKER_STRESS') for p in RANGES),
            '3_PERIOD_TAKER_POSITIVE': all(positive(periods[p], 'E_TAKER_STRESS') for p in RANGES),
            'ROBUST_NEIGHBORS': label == 'ROBUST',
            'LOW_FINAL_SAMPLE': periods['FINAL_TEST']['scenarios']['A_GROSS']['trades'] < 30}


def combined(trades):
    chronological = sorted(trades, key=lambda t: (t['exit_at'], t['entry_at']))
    return {name: metrics([t | trade_costs(t['entry'], t['exit_price'], t['risk'], t['direction'], SCENARIOS[name])
                           for t in chronological]) for name in ('C_MAKER_STRESS', 'E_TAKER_STRESS')}
