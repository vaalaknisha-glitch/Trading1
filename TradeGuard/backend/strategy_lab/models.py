"""Strict JSON research contract; unsupported parameters fail explicitly."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Timeframe = Literal['1m', '5m', '15m', '1h']
Indicator = Literal['EMA', 'RSI', 'MACD', 'ADX', 'ATR', 'ATR_PERCENT',
                    'BOLLINGER_BANDS', 'BOLLINGER_BAND_WIDTH', 'DONCHIAN', 'VOLUME', 'VOLUME_SPIKE']
MINUTES = {'1m': 1, '5m': 5, '15m': 15, '1h': 60}
DEFAULTS = {'RSI': {'period': 14}, 'MACD': {'fast': 12, 'slow': 26, 'signal': 9},
            'ADX': {'period': 14}, 'ATR': {'period': 14}, 'ATR_PERCENT': {'period': 14},
            'BOLLINGER_BANDS': {'period': 20, 'stddev': 2},
            'BOLLINGER_BAND_WIDTH': {'period': 20, 'stddev': 2}, 'DONCHIAN': {'period': 20},
            'EMA': {'period': 20}, 'VOLUME': {}, 'VOLUME_SPIKE': {'period': 20}}
COMPONENTS = {'MACD': {'macd', 'signal', 'histogram'},
              'BOLLINGER_BANDS': {'upper', 'middle', 'lower'}, 'DONCHIAN': {'high', 'low'}}


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, frozen=True)


class Source(Model):
    indicator: Indicator | None = None
    timeframe: Timeframe
    parameters: dict[str, float] = Field(default_factory=dict)
    left_source: Literal['indicator', 'open', 'high', 'low', 'close', 'volume'] = 'indicator'
    component: str | None = None
    shift: int = Field(default=0, ge=0, strict=True)

    @model_validator(mode='after')
    def supported(self):
        if self.left_source != 'indicator':
            if self.indicator is not None or self.parameters or self.component:
                raise ValueError('Candle sources cannot specify indicator parameters')
            return self
        if self.indicator is None:
            raise ValueError('Indicator source requires indicator')
        defaults = DEFAULTS[self.indicator]
        params = defaults | self.parameters
        if self.indicator in ('EMA', 'VOLUME_SPIKE'):
            n = params.get('period', 0)
            if set(params) != {'period'} or n < 1 or n > 10000 or int(n) != n:
                raise ValueError('period must be an integer in 1..10000')
        elif params != defaults:
            raise ValueError(f'{self.indicator} currently supports {defaults} only')
        allowed = COMPONENTS.get(self.indicator)
        if allowed and self.component not in allowed:
            raise ValueError(f'component required: {sorted(allowed)}')
        if not allowed and self.component is not None:
            raise ValueError('Scalar indicator has no component')
        return self


class Condition(Source):
    operator: Literal['GT', 'LT', 'CROSS_UP', 'CROSS_DOWN']
    right_source: Source | None = None
    value: float | None = None

    @model_validator(mode='after')
    def operand(self):
        if (self.right_source is None) == (self.value is None):
            raise ValueError('Specify exactly one right_source or value')
        return self


class Costs(Model):
    execution_mode: Literal['MAKER', 'TAKER'] = 'TAKER'
    maker_fee_bps_per_side: float = Field(default=2, ge=0, lt=10000)
    taker_fee_bps_per_side: float = Field(default=6, ge=0, lt=10000)
    slippage_bps_per_side: float = Field(default=2, ge=0, lt=10000)


class StrategyDefinition(Model):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    direction: Literal['LONG', 'SHORT']
    entry_timeframe: Timeframe
    context_timeframe: Timeframe
    conditions: tuple[Condition, ...] = Field(min_length=1)
    stop_loss_percent: float = Field(gt=0, lt=100)
    take_profit_percent: float = Field(gt=0, lt=100)
    costs: Costs = Field(default_factory=Costs)
