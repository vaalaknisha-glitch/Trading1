"""All tunable Phase 5 thresholds are validated at startup."""
from pathlib import Path
from typing import get_args
from pydantic import Field,model_validator,ConfigDict
from backend.structure.models import Model
from .models import Group,PatternType


class Phase5Config(Model):
    model_config=ConfigDict(validate_default=True)
    group_weights: dict[Group,float] = Field(default_factory=lambda:dict(zip(Group,[20,15,5,10,15,15,5,5,5,5])))
    min_history: int = Field(200,ge=30,le=1000)
    pattern_window: int = Field(20,ge=3,le=100)
    retest_atr: float = Field(.35,gt=0,le=2)
    rvol_expansion: float = Field(1.5,gt=1)
    volume_zscore: float = Field(2,gt=0)
    oi_change_percent: float = Field(.05,ge=0)
    extended_atr: float = Field(1.5,gt=0)
    chase_atr: float = Field(2.5,gt=0)
    extreme_atr: float = Field(4,gt=0)
    impulse_atr: float = Field(1.5,gt=0)
    min_rr: float = Field(1.5,gt=0)
    max_spread_percent: float = Field(.1,gt=0)
    setup_valid: float = Field(70,ge=0,le=100)
    setup_strong: float = Field(85,ge=0,le=100)
    entry_good: float = Field(75,ge=0,le=100)
    entry_acceptable: float = Field(55,ge=0,le=100)
    min_score_coverage: float = Field(.5,gt=0,le=1)
    confidence_high: float = Field(80,ge=0,le=100)
    confidence_medium: float = Field(50,ge=0,le=100)
    min_independent_groups: int = Field(4,ge=2,le=10)
    macro_interval: str = '240'
    primary_interval: str = '60'
    execution_interval: str = '1'
    cache_seconds: float = Field(5,ge=1,le=60)
    capacity: int = Field(24,ge=5,le=100)
    max_events: int = Field(1000,ge=100,le=10000)
    setup_group_weights: dict[str,dict[Group,float]] = Field(default_factory=lambda:{
        'BREAKOUT_RETEST':{'STRUCTURE':40,'PRICE_LOCATION':25,'VOLUME':15,'ORDER_FLOW':10,'DERIVATIVES':10},
        'LIQUIDITY_SWEEP':{'STRUCTURE':40,'LIQUIDITY':30,'ORDER_FLOW':20,'MOMENTUM':10},
        'FALSE_BREAKOUT':{'STRUCTURE':45,'LIQUIDITY':25,'VOLUME':15,'ORDER_FLOW':15},
        'RANGE_BREAKOUT':{'STRUCTURE':40,'MARKET_REGIME':25,'VOLUME':25,'ORDER_FLOW':10},
        'TREND_PULLBACK':{'STRUCTURE':30,'TREND':35,'PRICE_LOCATION':25,'ORDER_FLOW':10},
        'VOLUME_EXPANSION':{'VOLUME':60,'STRUCTURE':25,'MARKET_REGIME':15},
        'OI_EXPANSION':{'DERIVATIVES':60,'STRUCTURE':25,'ORDER_FLOW':15},
        'CVD_DIVERGENCE':{'ORDER_FLOW':60,'STRUCTURE':30,'LIQUIDITY':10},
        'LIQUIDATION_REVERSAL':{'DERIVATIVES':40,'STRUCTURE':40,'LIQUIDITY':20},
        'SUPPORT_RESISTANCE_REJECTION':{'STRUCTURE':35,'PRICE_LOCATION':45,'VOLUME':20},
        'VOLATILITY_COMPRESSION_BREAKOUT':{'VOLATILITY':40,'STRUCTURE':35,'VOLUME':25},
        'TREND_CONTINUATION':{'STRUCTURE':45,'TREND':30,'VOLUME':15,'ORDER_FLOW':10},
        'REVERSAL_WATCH':{'STRUCTURE':50,'LIQUIDITY':20,'ORDER_FLOW':20,'MOMENTUM':10}})

    @model_validator(mode='after')
    def relationships(self):
        if set(self.group_weights)!=set(Group) or abs(sum(self.group_weights.values())-100)>1e-6:raise ValueError('All ten group weights must sum to 100')
        if any(v<0 for v in self.group_weights.values()):raise ValueError('Weights cannot be negative')
        if set(self.setup_group_weights)!=set(get_args(PatternType)):raise ValueError('All pattern weight maps are required')
        for weights in self.setup_group_weights.values():
            if not weights or any(v<0 for v in weights.values()) or abs(sum(weights.values())-100)>1e-6:raise ValueError('Setup weights must sum to 100')
        if not self.extended_atr<self.chase_atr<self.extreme_atr:raise ValueError('Extension thresholds must increase')
        if self.setup_valid>self.setup_strong or self.entry_acceptable>self.entry_good:raise ValueError('Score thresholds must increase')
        if any(i not in {'1','5','15','60','240'} for i in [self.macro_interval,self.primary_interval,self.execution_interval]):raise ValueError('Unsupported MTF interval')
        return self

    @classmethod
    def load(cls):
        p=Path('config/phase5.json')
        return cls.model_validate_json(p.read_text(encoding='utf-8')) if p.exists() else cls()
