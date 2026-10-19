from datetime import datetime
from typing import Literal
from uuid import uuid4
from pydantic import Field,field_validator,model_validator
from backend.structure.models import Model
from backend.risk.models import utcnow

class PlanInput(Model):
    symbol: str = Field(min_length=1,max_length=40,pattern=r'^[A-Z0-9]+$')
    direction: Literal['LONG','SHORT']
    interval: Literal['1','5','15','60','240'] = '15'
    planned_entry: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_1: float = Field(gt=0)
    target_2: float | None = Field(None,gt=0)
    target_3: float | None = Field(None,gt=0)
    risk_pct: float = Field(.5,gt=0,le=100)
    setup_type: str = Field('MANUAL',max_length=100)
    setup_id: str | None = None
    thesis: str = Field(min_length=1,max_length=4000)
    expectations: tuple[str,...] = ()
    invalidation_level: float | None = Field(None,gt=0)
    notes: str = Field('',max_length=10000)
    countertrend: bool = False

    @model_validator(mode='after')
    def target_order(self):
        targets=[x for x in [self.target_1,self.target_2,self.target_3] if x is not None]
        side=1 if self.direction=='LONG' else -1
        if any((b-a)*side<=0 for a,b in zip(targets,targets[1:])):raise ValueError('Targets must increase in profit direction')
        return self

class TradePlan(PlanInput):
    id: str = Field(default_factory=lambda:str(uuid4()))
    created_at: datetime = Field(default_factory=utcnow)
    state: Literal['DRAFT','READY','ACTIVE','CLOSED','CANCELLED','INVALIDATED'] = 'DRAFT'
    setup_score: float | None = None
    entry_score: float | None = None
    risk_amount: float | None = None
    planned_RR: float | None = None
    reasons_for: tuple[str,...] = ()
    reasons_against: tuple[str,...] = ()
    review: dict = Field(default_factory=dict)
    market_snapshot: dict = Field(default_factory=dict)

class JournalTrade(Model):
    id: str
    trade_plan_id: str
    position_id: str
    symbol: str
    direction: Literal['LONG','SHORT']
    opened_at: datetime
    closed_at: datetime | None = None
    actual_entry: float
    actual_exit: float | None = None
    initial_quantity: float
    planned_stop: float
    risk_amount: float
    risk_pct: float
    pnl: float = 0
    r_result: float = 0
    mfe_r: float = 0
    mae_r: float = 0
    result: str = 'OPEN'
    simulated: bool = True
    countertrend: bool = False
    setup_type: str
    scores_at_entry: dict = Field(default_factory=dict)
    market_regime: str | None = None
    trader_risk_score: float | None = None
    exit_score: float | None = None
    exit_reason: str = ''
    notes: str = ''
    executions: tuple[dict,...] = ()
