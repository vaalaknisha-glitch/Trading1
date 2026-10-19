"""Human-readable Veles-style description, not a Veles API export."""
from .models import DEFAULTS


def describe_source(source):
    if source.left_source != 'indicator':
        text = source.left_source.upper()
    else:
        params = DEFAULTS[source.indicator] | source.parameters
        text = source.indicator + '(' + ', '.join(f'{key}={value:g}' for key, value in params.items()) + ')'
        if source.component:
            text += '.' + source.component
    return f'{text} [{source.timeframe}, shift{source.shift}]'


def pretty(strategy):
    operators = {'GT': '>', 'LT': '<', 'CROSS_UP': 'crosses above', 'CROSS_DOWN': 'crosses below'}
    lines = [f'{strategy.name} — {strategy.direction}',
             f'Entry {strategy.entry_timeframe}; context {strategy.context_timeframe}; ALL conditions:']
    for condition in strategy.conditions:
        right = describe_source(condition.right_source) if condition.right_source else f'{condition.value:g}'
        lines.append(f'{describe_source(condition)} {operators[condition.operator]} {right}')
    lines.append(f'SL {strategy.stop_loss_percent:g}%; TP {strategy.take_profit_percent:g}%')
    lines.append(f'Costs: {strategy.costs.model_dump()} (research assumptions)')
    return '\n'.join(lines)
