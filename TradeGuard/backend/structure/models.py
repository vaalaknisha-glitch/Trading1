"""Typed, descriptive structure contracts. No recommendations or trade scores."""
from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)

class TrendState(StrEnum):
    STRONG_BULLISH='STRONG_BULLISH'
    BULLISH='BULLISH'
    RANGE='RANGE'
    BEARISH='BEARISH'
    STRONG_BEARISH='STRONG_BEARISH'
    UNDEFINED='UNDEFINED'

class StructureConfig(Model):
    pivot_left: int = Field(3, ge=1, le=20)
    pivot_right: int = Field(3, ge=1, le=20)
    zone_atr: float = Field(.25, ge=0, le=5)
    zone_percent: float = Field(.10, ge=0, le=5)
    equal_atr: float = Field(.15, ge=0, le=5)
    equal_percent: float = Field(.05, ge=0, le=5)
    zone_min_touches: int = Field(2, ge=2, le=10)
    max_swings: int = Field(120, ge=10, le=1000)
    max_zones: int = Field(40, ge=2, le=200)
    max_events: int = Field(1000, ge=50, le=10000)
    range_window: int = Field(60, ge=10, le=500)
    range_min_bars: int = Field(20, ge=5, le=500)
    range_touches: int = Field(2, ge=2, le=10)
    range_max_atr: float = Field(12, gt=0)
    range_net_progress: float = Field(.35, ge=0, le=1)
    range_edge_atr: float = Field(.5, ge=0)
    acceptance_bars: int = Field(3, ge=2, le=20)
    failure_window: int = Field(5, ge=2, le=50)
    extension_thresholds: tuple[float,float,float] = (1.5,2.5,4.0)
    profile_bins: int = Field(40, ge=2, le=200)
    profile_bars: int = Field(200, ge=10, le=1000)
    value_area: float = Field(.70, gt=0, le=1)
    hvn_factor: float = Field(1.2, ge=1)
    lvn_factor: float = Field(.5, ge=0, le=1)
    retained_candles: int = Field(3000, ge=1000, le=20000)

    @model_validator(mode='after')
    def valid_relationships(self):
        a,b,c=self.extension_thresholds
        if not 0<a<b<c: raise ValueError('Extension thresholds must be positive and increasing')
        if self.range_min_bars>self.range_window: raise ValueError('range_min_bars exceeds window')
        if self.acceptance_bars>self.failure_window: raise ValueError('acceptance_bars exceeds failure_window')
        return self

    @classmethod
    def preset(cls, sensitivity: str):
        pairs={'MICRO':(1,1),'SHORT_TERM':(3,3),'STRUCTURAL':(5,5)}
        left,right=pairs[sensitivity]
        return cls(pivot_left=left,pivot_right=right)

class Swing(Model):
    id: str
    side: str
    price: float
    pivot_timestamp: datetime
    confirmation_timestamp: datetime
    strength: int
    pivot_left: int
    pivot_right: int
    confirmed: bool = True
    classification: str | None = None

class StructureEvent(Model):
    id: str
    type: str
    timestamp: datetime
    confirmation_timestamp: datetime
    confirmed: bool = True
    direction: str | None = None
    side: str | None = None
    level: float | None = None
    broken_level: float | None = None
    breakout_price: float | None = None
    pivot_timestamp: datetime | None = None
    breakout_timestamp: datetime | None = None
    source_pivot: str | None = None
    source_level_type: str | None = None
    classification: str | None = None
    previous_structure_state: str | None = None
    break_distance_percent: float | None = None
    break_distance_atr: float | None = None
    wick_extreme: float | None = None
    close: float | None = None
    penetration_distance: float | None = None
    penetration_atr: float | None = None
    related_event_id: str | None = None

class Zone(Model):
    id: str
    lower_bound: float
    upper_bound: float
    center: float
    touches: int
    reactions: int = 0
    first_seen: datetime
    last_seen: datetime
    role: str
    strength: float
    broken: bool = False
    role_flips: int = 0

class LiquidityLevel(Model):
    id: str
    type: str
    side: str
    price: float
    known_since: datetime
    touches: int = 1

class RangeSnapshot(Model):
    range_high: float
    range_low: float
    range_mid: float
    width_absolute: float
    width_percent: float | None
    width_atr: float | None
    start_timestamp: datetime
    last_timestamp: datetime
    confirmation_timestamp: datetime
    touch_count_high: int
    touch_count_low: int
    confidence: float

class Distance(Model):
    reference: float | None = None
    absolute: float | None = None
    percent: float | None = None
    atr: float | None = None

class PricePositionSnapshot(Model):
    ema20: Distance
    ema50: Distance
    ema200: Distance
    vwap: Distance
    nearest_support: Distance
    nearest_resistance: Distance
    protected_level: Distance
    range_midpoint: Distance
    range_high: Distance
    range_low: Distance
    extension_state: str

class PriceBin(Model):
    lower: float
    upper: float
    center: float
    volume: float

class VolumeProfile(Model):
    method: str = 'CANDLE_APPROXIMATION'
    profile: str
    bins: tuple[PriceBin,...]
    poc: float | None
    vah: float | None
    val: float | None
    hvns: tuple[float,...]
    lvns: tuple[float,...]
    total_volume: float
    profile_start: datetime | None
    profile_end: datetime | None
    value_area_fraction: float
    confirmed: bool
    complete: bool

class ProfileSummary(Model):
    method: str = 'CANDLE_APPROXIMATION'
    poc: float | None = None
    vah: float | None = None
    val: float | None = None
    nearest_hvn: float | None = None
    nearest_lvn: float | None = None
    price_vs_poc: str | None = None
    price_vs_value_area: str | None = None
    distance_to_poc_atr: float | None = None
    distance_to_vah_atr: float | None = None
    distance_to_val_atr: float | None = None

class StructureSnapshot(Model):
    symbol: str
    interval: str
    timestamp: datetime
    confirmed_candle_timestamp: datetime | None
    status: str
    history_start: datetime
    bars_processed: int
    trend_state: TrendState
    structure_state: str
    market_phase: str
    last_swing_high: Swing | None = None
    last_swing_low: Swing | None = None
    last_hh: Swing | None = None
    last_hl: Swing | None = None
    last_lh: Swing | None = None
    last_ll: Swing | None = None
    protected_high: Swing | None = None
    protected_low: Swing | None = None
    last_bos: StructureEvent | None = None
    last_choch: StructureEvent | None = None
    support_zones: tuple[Zone,...] = ()
    resistance_zones: tuple[Zone,...] = ()
    previous_day_high: float | None = None
    previous_day_low: float | None = None
    previous_week_high: float | None = None
    previous_week_low: float | None = None
    equal_highs: tuple[LiquidityLevel,...] = ()
    equal_lows: tuple[LiquidityLevel,...] = ()
    liquidity_levels: tuple[LiquidityLevel,...] = ()
    active_range: RangeSnapshot | None = None
    recent_liquidity_events: tuple[StructureEvent,...] = ()
    recent_events: tuple[StructureEvent,...] = ()
    extension_state: str = 'UNDEFINED'
    price_position: PricePositionSnapshot | None = None
    volume_profile_summary: ProfileSummary | None = None

class MarketStateSnapshot(Model):
    evidence_quality: dict[str,str] = Field(default_factory=dict)
    participation_state: str = 'UNDEFINED'
    price_oi_state: str = 'UNDEFINED'
    aggression_state: str = 'UNDEFINED'
    cvd_state: str = 'UNDEFINED'
    oi_state: str = 'UNDEFINED'
    funding_state: str = 'UNDEFINED'
    positioning_state: str = 'UNDEFINED'
    liquidation_state: str = 'UNDEFINED'
    orderbook_state: str = 'UNDEFINED'
    symbol: str
    interval: str
    timestamp: datetime
    status: str
    trend_state: TrendState
    structure_state: str
    market_phase: str
    momentum_state: str
    volatility_state: str
    volume_state: str
    extension_state: str
    regime: str
    reasons: tuple[str,...]
    structure: StructureSnapshot
    price_position: PricePositionSnapshot
    volume_profile: ProfileSummary
