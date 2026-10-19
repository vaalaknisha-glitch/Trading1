from datetime import datetime
from typing import Literal
from pydantic import Field
from backend.structure.models import Model

class PositionState(Model):
    id: str
    symbol: str
    direction: Literal['LONG','SHORT']
    interval: str = '15'
    entry_price: float = Field(gt=0)
    current_price: float | None = None
    stop_price: float = Field(gt=0)
    initial_stop: float = Field(gt=0)
    targets: tuple[float,...] = ()
    quantity: float = Field(ge=0)
    initial_quantity: float = Field(gt=0)
    initial_risk_R: float = Field(gt=0,description='Initial monetary risk in USDT; fixed denominator for all R metrics')
    current_R: float | None = None
    realized_R: float = 0
    unrealized_R: float | None = None
    realized_pnl: float = 0
    mfe_absolute: float = 0
    mae_absolute: float = 0
    mfe_percent: float = 0
    mae_percent: float = 0
    MFE: float = 0
    MAE: float = 0
    highest_price_since_entry: float
    lowest_price_since_entry: float
    opened_at: datetime
    last_update: datetime | None = None
    closed_at: datetime | None = None
    setup_id: str | None = None
    trade_plan_id: str
    simulated: bool = True
    state: Literal['ACTIVE','CLOSED'] = 'ACTIVE'
    version: int = 0
    observation_gap: bool = False
    decision: dict | None = None

class OpenPositionRequest(Model):
    trade_plan_id: str
    actual_entry: float | None = Field(None,gt=0)
    quantity: float | None = Field(None,gt=0)

class ExitRequest(Model):
    fraction: float = Field(1,gt=0,le=1)
    price: float = Field(gt=0)
    reason: str = Field(min_length=1,max_length=1000)
    notes: str = Field('',max_length=10000)
    request_id: str = Field(min_length=8,max_length=100)
    expected_version: int = Field(ge=0)

class ProtectionRequest(Model):
    mode: Literal['STRUCTURE','ATR','EMA','VWAP','MANUAL'] = 'STRUCTURE'
    manual_level: float | None = Field(None,gt=0)

class PositionDecisionSnapshot(Model):
    symbol: str
    position_id: str
    timestamp: datetime
    position_health_score: float | None
    position_health_state: Literal['HEALTHY','HEALTHY_BUT_EXTENDED','WEAKENING','AT_RISK','THESIS_BROKEN']
    exit_score: float | None
    exit_state: Literal['HOLD','HOLD_WITH_CAUTION','TAKE_PARTIAL_PROFIT','TIGHTEN_PROTECTION','EXIT_WATCH','THESIS_BROKEN','EXIT_CONFIRMATION']
    early_exit_risk: Literal['NONE','ELEVATED','HIGH','UNAVAILABLE']
    thesis_state: Literal['THESIS_VALID','THESIS_WEAKENING','THESIS_INVALIDATED','UNAVAILABLE']
    current_R: float | None
    MFE_R: float | None
    MAE_R: float | None
    evidence_to_hold: tuple[str,...]
    evidence_to_exit: tuple[str,...]
    warnings: tuple[str,...]
    important_levels: tuple[float,...]
    suggested_protection_level: float | None
    suggested_partial_fraction: float | None = None
    data_quality: dict[str,str]
    evidence_coverage: float
    groups: dict[str,float|None]
    note: str = 'Heuristic evidence, not probability. No position or order is changed by this review.'
