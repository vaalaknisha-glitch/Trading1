from typing import Literal
from pydantic import Field, model_validator
from ..models import Model, Condition, Costs, Timeframe, StrategyDefinition, MINUTES


class StopPolicy(Model):
    kind: Literal['FIXED_PERCENT', 'ATR_MULTIPLE', 'STRUCTURE', 'STRUCTURE_ATR_BUFFER', 'HYBRID_MAX_DISTANCE']
    percent: float | None = Field(default=None, gt=0, lt=100)
    atr_period: Literal[14] = 14
    atr_multiple: float | None = Field(default=None, gt=0)
    atr_buffer: float = Field(default=0, ge=0)

    @model_validator(mode='after')
    def required(self):
        if self.kind == 'FIXED_PERCENT' and self.percent is None:
            raise ValueError('FIXED_PERCENT requires percent')
        if self.kind in ('ATR_MULTIPLE', 'HYBRID_MAX_DISTANCE') and self.atr_multiple is None:
            raise ValueError('ATR multiple required')
        return self


class ProfitPolicy(Model):
    kind: Literal['FIXED_PERCENT_TARGET', 'R_MULTIPLE_TARGET', 'ATR_MULTIPLE_TARGET', 'STRUCTURE_TARGET', 'NO_HARD_TARGET']
    value: float | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def required(self):
        if self.kind in ('FIXED_PERCENT_TARGET', 'R_MULTIPLE_TARGET', 'ATR_MULTIPLE_TARGET') and self.value is None:
            raise ValueError('Target value required')
        return self


class BreakEven(Model):
    enabled: bool = False
    activation_r: float = Field(default=1, gt=0)
    offset_r: float | None = Field(default=0, ge=0)
    offset_bps: float | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def offsets(self):
        if self.offset_bps is not None and self.offset_r not in (None, 0):
            raise ValueError('Use offset_r OR offset_bps')
        return self


class Trailing(Model):
    enabled: bool = False
    kind: Literal['ATR', 'STRUCTURE', 'EMA'] = 'ATR'
    activation_r: float = Field(default=1.5, ge=0)
    atr_period: Literal[14] = 14
    atr_multiple: float = Field(default=2, gt=0)
    atr_buffer: float = Field(default=0, ge=0)
    ema_period: int = Field(default=20, ge=1, le=10000)


class Partial(Model):
    trigger: Literal['R_MULTIPLE', 'FIXED_PERCENT', 'ATR_MULTIPLE']
    value: float = Field(gt=0)
    close_fraction: float = Field(gt=0, le=1)


class Management(Model):
    break_even: BreakEven = Field(default_factory=BreakEven)
    trailing: Trailing = Field(default_factory=Trailing)
    partials: tuple[Partial, ...] = ()
    max_bars: int | None = Field(default=None, ge=1, strict=True)
    time_stop_basis: Literal['EXECUTION', 'SIGNAL'] = 'EXECUTION'
    opposite_signal_exit: bool = False

    @model_validator(mode='after')
    def fractions(self):
        if sum(p.close_fraction for p in self.partials) > 1+1e-12:
            raise ValueError('Partial fractions sum must be <=1')
        return self


class StrategyV2(Model):
    schema_version: Literal['STRATEGY_LAB_V2']
    id: str
    name: str
    direction: Literal['LONG', 'SHORT']
    signal_timeframe: Timeframe
    execution_timeframe: Timeframe = '1m'
    entry_conditions: tuple[Condition, ...] = Field(min_length=1)
    initial_stop_policy: StopPolicy
    profit_policy: ProfitPolicy
    management_policy: Management = Field(default_factory=Management)
    execution_policy: Costs = Field(default_factory=Costs)

    @model_validator(mode='after')
    def resolution(self):
        if MINUTES[self.execution_timeframe] > MINUTES[self.signal_timeframe]:
            raise ValueError('Execution cannot be coarser than signal')
        return self


def parse_strategy(value):
    """Old unversioned JSON delegates unchanged to the original V1 model."""
    if isinstance(value, str):
        import json
        value = json.loads(value)
    obj = dict(value)
    version = obj.get('schema_version')
    if version in (None, 'STRATEGY_LAB_V1'):
        obj.pop('schema_version', None)
        return StrategyDefinition.model_validate(obj)
    return StrategyV2.model_validate(obj)
