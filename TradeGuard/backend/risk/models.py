"""Local risk contracts. Percent values are percentage points, never fractions."""
from datetime import datetime,timezone
from typing import Literal
from pydantic import Field,model_validator
from backend.structure.models import Model

def utcnow():return datetime.now(timezone.utc)

class RiskProfile(Model):
    account_equity: float | None = Field(None,gt=0)
    risk_per_trade_pct: float = Field(.5,gt=0,le=100)
    max_daily_loss_pct: float = Field(2,gt=0,le=100)
    max_daily_risk_pct: float = Field(3,gt=0,le=100)
    max_trades_per_day: int = Field(5,ge=1)
    max_consecutive_losses: int = Field(2,ge=1)
    cooldown_after_losses_minutes: int = Field(30,ge=0)
    minimum_reward_risk: float = Field(2,gt=0)
    minimum_setup_score: float = Field(70,ge=0,le=100)
    minimum_entry_score: float = Field(55,ge=0,le=100)
    maximum_allowed_leverage: float = Field(5,ge=1)
    allow_countertrend_trades: bool = False
    strict_mode: bool = True

class Phase6Config(Model):
    profile: RiskProfile = Field(default_factory=RiskProfile)
    revenge_window_minutes: int = Field(15,ge=1)
    revenge_size_increase: float = Field(1.5,gt=1)
    rapid_trade_minutes: int = Field(5,ge=1)
    max_trades_per_hour: int = Field(3,ge=1)
    fomo_entry_score: float = Field(35,ge=0,le=100)
    fomo_extension_atr: float = Field(2.5,gt=0)
    fomo_extreme_atr: float = Field(4,gt=0)
    fomo_confirmation_atr: float = Field(3,gt=0)
    fomo_vwap_atr: float = Field(3,gt=0)
    fomo_impulse_atr: float = Field(4,gt=0)
    planned_price_deviation_pct: float = Field(1,gt=0)
    early_exit_max_score: float = Field(25,ge=0,le=100)
    exit_watch_score: float = Field(40,ge=0,le=100)
    exit_confirmation_score: float = Field(65,ge=0,le=100)
    min_evidence_coverage: float = Field(.5,gt=0,le=1)
    partial_min_r: float = Field(1,ge=0)
    partial_extension_atr: float = Field(2.5,gt=0)
    partial_fraction: float = Field(.25,gt=0,lt=1)
    liquidity_near_atr: float = Field(.5,gt=0)
    trailing_atr: float = Field(2,gt=0)
    max_active_positions: int = Field(12,ge=1,le=100)
    exit_weights: dict[str,float] = Field(default_factory=lambda:{'STRUCTURE':45,'ORDER_FLOW':20,'DERIVATIVES':10,'PRICE_LOCATION':15,'MOMENTUM':5,'VOLUME':5})
    health_weights: dict[str,float] = Field(default_factory=lambda:{'STRUCTURE':50,'ORDER_FLOW':15,'DERIVATIVES':10,'PRICE_LOCATION':15,'MOMENTUM':5,'VOLUME':5})

    @model_validator(mode='after')
    def valid_weights(self):
        keys={'STRUCTURE','ORDER_FLOW','DERIVATIVES','PRICE_LOCATION','MOMENTUM','VOLUME'}
        for weights in [self.exit_weights,self.health_weights]:
            if set(weights)!=keys or any(v<0 for v in weights.values()) or abs(sum(weights.values())-100)>1e-6:raise ValueError('Six independent group weights must sum to 100')
        if self.fomo_extension_atr>=self.fomo_extreme_atr or self.exit_watch_score>=self.exit_confirmation_score:raise ValueError('Thresholds must increase')
        return self

    @classmethod
    def load(cls):
        from pathlib import Path
        p=Path('config/phase6.json')
        return cls.model_validate_json(p.read_text(encoding='utf-8')) if p.exists() else cls()

class Sizing(Model):
    risk_amount: float
    risk_pct: float
    stop_distance_percent: float
    stop_distance: float
    position_notional: float
    quantity: float
    planned_rr: float
    note: str = 'Linear USDT contract estimate before fees/slippage; leverage does not define monetary risk.'

class DailySession(Model):
    date: str
    pnl_today: float = 0
    r_today: float = 0
    trades_today: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    cooldown_until: datetime | None = None
    daily_risk_used: float = 0
    daily_risk_pct: float | None = None
    daily_loss_pct: float | None = None
    trader_risk_score: float = 0
    trader_risk_state: str = 'NORMAL'
    trades_per_hour: int = 0
    minutes_since_last_trade: float | None = None
    frequency_after_losses: int = 0
    frequency_after_wins: int = 0
    quality: str = 'MANUAL_JOURNAL_ONLY'

class BehaviorResult(Model):
    score: float = Field(0,ge=0,le=100)
    state: str = 'NORMAL'
    evidence: tuple[str,...] = ()
    measurements: dict[str,float|None] = Field(default_factory=dict)

class TradePermissionResult(Model):
    state: Literal['ALLOWED','ALLOWED_WITH_WARNING','WAIT','BLOCKED']
    sizing: Sizing | None = None
    trader_risk: BehaviorResult
    fomo: BehaviorResult
    revenge: BehaviorResult
    overtrading: BehaviorResult
    blocks: tuple[str,...] = ()
    warnings: tuple[str,...] = ()
    waiting_for: tuple[str,...] = ()
    market_setup_score: float | None = None
    market_entry_score: float | None = None
    data_quality: str
    note: str = 'BLOCKED is local decision support; TradeGuard cannot prevent external trading.'
