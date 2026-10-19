"""Frozen, bounded structured random search space V1. No expression search."""
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from pydantic import Field, model_validator
from .models import Model, StrategyDefinition, Condition, Source, Costs, DEFAULTS

SL = (.30, .40, .50, .60, .75, 1.0, 1.25)
TP = (.40, .50, .70, .90, 1.20, 1.50, 2.0)
RSI = {'LONG': (45, 50, 55, 60, 65), 'SHORT': (35, 40, 45, 50, 55)}
ADX = (15, 20, 25, 30, 35)
VOLUME = (1.1, 1.25, 1.5, 1.75, 2.0)
ATR = (.05, .10, .20, .30)
WIDTH = (.5, 1.0, 2.0)
SPACE = dict(version=1, ema_pairs=((20, 50), (20, 100), (50, 100), (50, 200)),
             rsi=RSI, adx=ADX, volume_spike=VOLUME, atr_percent_min=ATR, bb_width_min=WIDTH,
             sl=SL, tp=TP, donchian_period=20, max_conditions=4,
             trigger_types=('rsi_threshold', 'rsi_slope', 'rsi_both', 'macd_level', 'macd_cross'),
             activity_types=('none', 'volume', 'atr', 'bb_width', 'bb_location'),
             context_types=('none', 'ema20_50', 'ema20_100', 'ema50_100', 'ema50_200', 'donchian'),
             adx_probability=.35, bb_components=('middle', 'outer'),
             timeframe_pairs=(('1m', '5m'), ('1m', '15m'), ('5m', '15m'), ('5m', '1h')))
SCENARIOS = {
    'A_GROSS': Costs(maker_fee_bps_per_side=0, taker_fee_bps_per_side=0, slippage_bps_per_side=0),
    'B_MAKER_IDEAL': Costs(execution_mode='MAKER', maker_fee_bps_per_side=3.24, taker_fee_bps_per_side=9, slippage_bps_per_side=0),
    'C_MAKER_STRESS': Costs(execution_mode='MAKER', maker_fee_bps_per_side=3.24, taker_fee_bps_per_side=9, slippage_bps_per_side=1),
    'D_TAKER_IDEAL': Costs(maker_fee_bps_per_side=3.24, taker_fee_bps_per_side=9, slippage_bps_per_side=0),
    'E_TAKER_STRESS': Costs(maker_fee_bps_per_side=3.24, taker_fee_bps_per_side=9, slippage_bps_per_side=2),
}


class SearchConfig(Model):
    experiment_id: str = Field(pattern=r'^[a-zA-Z0-9_-]+$')
    symbol: str = 'ADAUSDT'
    cache: Path
    train_start: datetime
    train_end: datetime
    reserved_start: datetime
    budget: int = Field(default=3000, ge=1, le=100000)
    seed: int = 90210
    stage1_days: int = Field(default=7, ge=1)
    stage1_min_trades: int = Field(default=3, ge=0)
    stage1_min_expectancy: float = -.5
    stage1_max_drawdown: float = Field(default=100, gt=0)
    min_trades: int = Field(default=60, ge=1)
    require_taker_positive: bool = False
    shortlist_limit: int = Field(default=50, ge=1, le=50)

    @model_validator(mode='after')
    def boundaries(self):
        dates = (self.train_start, self.train_end, self.reserved_start)
        if any(d.tzinfo is None for d in dates):
            raise ValueError('Explicit timezone required')
        if not self.train_start < self.train_end <= self.reserved_start:
            raise ValueError('Train must end before reserved periods')
        return self


def canonical(strategy):
    obj = strategy.model_dump(mode='json', exclude={'id', 'name', 'costs'})
    for c in obj['conditions']:
        c['parameters'] = {k: float(v) for k, v in (DEFAULTS.get(c['indicator'], {}) | c['parameters']).items()}
        if c['right_source']:
            right = c['right_source']
            right['parameters'] = {k: float(v) for k, v in (DEFAULTS.get(right['indicator'], {}) | right['parameters']).items()}
    obj['conditions'].sort(key=lambda c: json.dumps(c, sort_keys=True))
    return obj


def strategy_hash(strategy):
    return hashlib.sha256(json.dumps(canonical(strategy), sort_keys=True).encode()).hexdigest()


def generate(budget=3000, seed=90210):
    rng, result, seen, attempts = random.Random(seed), [], set(), 0
    while len(result) < budget:
        if attempts > budget * 100:
            raise ValueError('Unique candidate budget exceeds practical space')
        attempts += 1
        bucket = len(result) % 4
        direction = 'LONG' if bucket < 2 else 'SHORT'
        tf = '1m' if bucket % 2 == 0 else '5m'
        context = rng.choice(('5m', '15m') if tf == '1m' else ('15m', '1h'))
        op = 'GT' if direction == 'LONG' else 'LT'
        cross = 'CROSS_UP' if direction == 'LONG' else 'CROSS_DOWN'
        rules = []
        kind = rng.randrange(6)
        if kind == 0:
            context = '5m' if tf == '1m' else '15m'
        if 1 <= kind <= 4:
            fast, slow = SPACE['ema_pairs'][kind-1]
            rules.append(Condition(indicator='EMA', timeframe=context, parameters={'period': fast}, operator=op,
                right_source=Source(indicator='EMA', timeframe=context, parameters={'period': slow})))
        elif kind == 5:
            rules.append(Condition(timeframe=context, left_source='close', operator=op,
                right_source=Source(indicator='DONCHIAN', timeframe=context, component='high' if direction == 'LONG' else 'low', shift=1)))
        trigger = rng.randrange(5)
        if trigger in (0, 2):
            rules.append(Condition(indicator='RSI', timeframe=tf, operator=op, value=rng.choice(RSI[direction])))
        if trigger in (1, 2):
            rules.append(Condition(indicator='RSI', timeframe=tf, operator=op,
                right_source=Source(indicator='RSI', timeframe=tf, shift=1)))
        if trigger in (3, 4):
            rules.append(Condition(indicator='MACD', timeframe=tf, component='macd', operator=op if trigger == 3 else cross,
                right_source=Source(indicator='MACD', timeframe=tf, component='signal')))
        if rng.random() < .35 and len(rules) < 4:
            rules.append(Condition(indicator='ADX', timeframe=tf, operator='GT', value=rng.choice(ADX)))
        activity = rng.randrange(5)
        if activity and len(rules) < 4:
            if activity <= 3:
                indicator, values = [('VOLUME_SPIKE', VOLUME), ('ATR_PERCENT', ATR), ('BOLLINGER_BAND_WIDTH', WIDTH)][activity-1]
                rules.append(Condition(indicator=indicator, timeframe=tf, operator='GT', value=rng.choice(values)))
            else:
                component = rng.choice(('middle', 'upper' if direction == 'LONG' else 'lower'))
                rules.append(Condition(timeframe=tf, left_source='close', operator=op,
                    right_source=Source(indicator='BOLLINGER_BANDS', timeframe=tf, component=component)))
        s = StrategyDefinition(id='candidate', name='TRAIN research', direction=direction, entry_timeframe=tf,
            context_timeframe=context, conditions=rules, stop_loss_percent=rng.choice(SL), take_profit_percent=rng.choice(TP), costs=SCENARIOS['A_GROSS'])
        digest = strategy_hash(s)
        if digest in seen:
            continue
        seen.add(digest)
        normalized = canonical(s)
        s = StrategyDefinition(**normalized, id=digest, name=f'TRAIN {direction} {tf} {digest[:10]}', costs=SCENARIOS['A_GROSS'])
        result.append(s)
    return result, dict(generated=attempts, duplicates_removed=attempts-budget, unique=budget)


def neighbors(strategy):
    def adjacent(values, value):
        values = sorted(values)
        return [v for i, v in enumerate(values) if abs(i-values.index(value)) == 1]
    result = {'stop_loss_percent': adjacent(SL, strategy.stop_loss_percent),
              'take_profit_percent': adjacent(TP, strategy.take_profit_percent), 'conditions': []}
    for i, c in enumerate(strategy.conditions):
        values = {'RSI': RSI[strategy.direction], 'ADX': ADX, 'VOLUME_SPIKE': VOLUME,
                  'ATR_PERCENT': ATR, 'BOLLINGER_BAND_WIDTH': WIDTH}.get(c.indicator)
        if values and c.value in values:
            result['conditions'].append(dict(index=i, field='value', neighbors=adjacent(values, c.value)))
    return result
