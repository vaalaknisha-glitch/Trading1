"""Typed causal observations, patterns and decision-support contracts."""
from datetime import datetime
from enum import StrEnum
from typing import Literal
from pydantic import Field
from backend.structure.models import Model, MarketStateSnapshot
from backend.indicators.models import IndicatorSnapshot
from backend.market.models import Candle
from backend.orderflow.models import OrderFlowSnapshot
from backend.derivatives.models import DerivativesSnapshot


class Group(StrEnum):
    STRUCTURE='STRUCTURE'
    TREND='TREND'
    MOMENTUM='MOMENTUM'
    VOLUME='VOLUME'
    ORDER_FLOW='ORDER_FLOW'
    DERIVATIVES='DERIVATIVES'
    VOLATILITY='VOLATILITY'
    LIQUIDITY='LIQUIDITY'
    PRICE_LOCATION='PRICE_LOCATION'
    MARKET_REGIME='MARKET_REGIME'

Direction=Literal['BULLISH','BEARISH','NEUTRAL']
PatternState=Literal['DEVELOPING','CONFIRMING','CONFIRMED','WEAKENING','INVALIDATED']
QualityState=Literal['COMPLETE','GOOD','PARTIAL','DEGRADED','UNUSABLE']
PatternType=Literal['BREAKOUT_RETEST','LIQUIDITY_SWEEP','FALSE_BREAKOUT','RANGE_BREAKOUT','TREND_PULLBACK','VOLUME_EXPANSION','OI_EXPANSION','CVD_DIVERGENCE','LIQUIDATION_REVERSAL','SUPPORT_RESISTANCE_REJECTION','VOLATILITY_COMPRESSION_BREAKOUT','TREND_CONTINUATION','REVERSAL_WATCH']


class EvidenceQuality(Model):
    state: QualityState
    coverage: float = Field(ge=0,le=1)
    sources: dict[str,str] = Field(default_factory=dict)
    disabled: dict[str,str] = Field(default_factory=dict)
    reasons: tuple[str,...] = ()


class GroupEvidence(Model):
    group: Group
    value: float | None = Field(None,ge=-1,le=1)
    available: bool = False
    reasons: tuple[str,...] = ()


class PatternResult(Model):
    id: str
    symbol: str
    interval: str
    timestamp: datetime
    pattern_type: PatternType
    direction: Direction
    state: PatternState
    stage: str = ''
    confirmed_at: datetime | None = None
    reference_price: float | None = None
    quality: float | None = Field(None,ge=0,le=100)
    evidence_for: tuple[str,...] = ()
    evidence_against: tuple[str,...] = ()
    required_missing_confirmations: tuple[str,...] = ()
    invalidation_level: float | None = None
    important_levels: tuple[float,...] = ()
    data_quality: EvidenceQuality
    expected_groups: tuple[Group,...] = ()


class TimeframeState(Model):
    interval: str
    timestamp: datetime
    direction: Direction
    regime: str
    confirmed: bool = True


class MultiTimeframeContext(Model):
    frames: dict[str,TimeframeState] = Field(default_factory=dict)
    alignment: str = 'UNAVAILABLE'
    conflicts: tuple[str,...] = ()
    missing: tuple[str,...] = ()
    dominant_timeframe: str | None = None
    entry_timeframe_state: str = 'UNAVAILABLE'


class Frame(Model):
    candle: Candle
    timestamp: datetime
    # Set only by the live adapter; absent for historical/replay frames.
    live_book_as_of: datetime | None = None
    market: MarketStateSnapshot
    indicators: IndicatorSnapshot
    flow: OrderFlowSnapshot | None = None
    derivatives: DerivativesSnapshot | None = None
    mtf: MultiTimeframeContext = Field(default_factory=MultiTimeframeContext)
    history_contiguous: bool = True


class HardGateResult(Model):
    code: str
    effect: Literal['WAIT','SKIP','NO_ENTRY']
    reason: str


class ScoreResult(Model):
    value: float | None = Field(None,ge=0,le=100)
    coverage: float = Field(ge=0,le=1)
    contributions: dict[str,float] = Field(default_factory=dict)
    missing_groups: tuple[str,...] = ()
    explanation: str


class DecisionSnapshot(Model):
    symbol: str
    timestamp: datetime
    setup_interval: str
    entry_interval: str
    direction: Direction
    market_score: float | None
    setup_score: float | None
    entry_score: float | None
    entry_state: Literal['GOOD','ACCEPTABLE','LATE','CHASE','POOR','NO_ENTRY']
    reversal_watch_score: float | None
    reversal_confirmation_score: float | None
    reversal_stage: str
    opportunity_state: Literal['STRONG_SETUP','VALID_SETUP','WATCH','WAIT_FOR_CONFIRMATION','WAIT_FOR_RETEST','WAIT_FOR_BETTER_ENTRY','REVERSAL_WATCH','SKIP','NO_ENTRY']
    detected_patterns: tuple[PatternResult,...]
    market_regime: str
    multi_timeframe_context: MultiTimeframeContext
    hard_gates: tuple[HardGateResult,...]
    evidence_for: tuple[str,...]
    evidence_against: tuple[str,...]
    waiting_for: tuple[str,...]
    invalidation_level: float | None
    important_levels: tuple[float,...]
    data_quality: EvidenceQuality
    confidence: Literal['LOW','MEDIUM','HIGH']
    classification_confidence: float = Field(ge=0,le=100)
    groups: tuple[GroupEvidence,...]
    score_details: dict[str,ScoreResult]
    geometry: dict[str,float|None] = Field(default_factory=dict)
    note: str = 'Scores measure rule agreement, not win probability. No order execution.'
