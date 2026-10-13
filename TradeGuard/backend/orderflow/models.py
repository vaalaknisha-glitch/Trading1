from datetime import datetime
from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, AliasChoices, model_validator
from backend.market.models import utc_datetime


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class AggressorSide(StrEnum):
    BUY = 'BUY'
    SELL = 'SELL'


class DataQuality(StrEnum):
    LIVE = 'LIVE'
    STALE = 'STALE'
    INITIALIZING = 'INITIALIZING'
    GAPPED = 'GAPPED'
    UNAVAILABLE = 'UNAVAILABLE'


class ObservationGap(Model):
    start: datetime
    end: datetime | None = None
    reason: str


class FlowConfig(Model):
    tier2_limit: int = Field(8, ge=1, le=32)
    tier3_limit: int = Field(3, ge=1, le=8)
    lease_seconds: int = Field(90, ge=10)
    book_depth: Literal[50, 200] = 50
    book_windows: tuple[float, ...] = (.1, .25, .5, 1.)
    wall_multiple: float = Field(5, ge=2)
    wall_persistence_seconds: float = Field(10, ge=1)
    book_stale_seconds: float = Field(10, ge=1)
    queue_messages: int = Field(1000, ge=10, le=10000)
    memory_trades: int = Field(100000, ge=1000, le=500000)
    memory_minutes: int = Field(2880, ge=1440, le=10080)
    memory_seconds: int = Field(3600, ge=60, le=86400)
    raw_retention_hours: int = Field(24, ge=1, le=168)
    aggregate_retention_days: int = Field(30, ge=2, le=365)
    max_raw_rows: int = Field(2000000, ge=1000)
    flush_seconds: float = Field(2, ge=.1, le=30)
    rest_refresh_seconds: int = Field(60, ge=10)
    stats_window: int = Field(100, ge=20, le=1000)
    profile_bins: int = Field(40, ge=2, le=200)
    value_area: float = Field(.7, gt=0, le=1)

    @model_validator(mode='after')
    def valid_windows(self):
        if not self.book_windows or any(not 0<w<=10 for w in self.book_windows):
            raise ValueError('Book windows must be positive percentages up to 10')
        if self.tier3_limit>self.tier2_limit: raise ValueError('Tier 3 cannot exceed Tier 2')
        return self


class Trade(Model):
    symbol: str
    timestamp: datetime
    price: float = Field(gt=0)
    size: float = Field(gt=0,validation_alias=AliasChoices('size','quantity'),serialization_alias='quantity')
    notional: float = Field(gt=0)
    taker_side: AggressorSide = Field(validation_alias=AliasChoices('taker_side','aggressor_side'),serialization_alias='aggressor_side')
    trade_id: str = Field(min_length=1)
    sequence: int | None = None
    _utc = field_validator('timestamp', mode='before')(utc_datetime)

    @property
    def quantity(self): return self.size

    @property
    def aggressor_side(self): return self.taker_side


class FlowBucket(Model):
    timestamp: datetime
    buy_volume: float = 0
    sell_volume: float = 0
    buy_notional: float = 0
    sell_notional: float = 0
    buy_trade_count: int = 0
    sell_trade_count: int = 0
    trade_count: int = 0
    total_volume: float = 0
    delta: float = 0
    notional_delta: float = 0
    delta_percent: float | None = None
    cvd: float = 0
    rolling_cvd: float = 0
    confirmed: bool = False
    complete: bool = False


class Divergence(Model):
    direction: Literal['BULLISH', 'BEARISH']
    timestamp: datetime
    price_pivots: tuple[float, float]
    pivot_timestamps: tuple[datetime, datetime]
    cvd_pivots: tuple[float, float]
    confirmed: bool = True
    strength: float


class Wall(Model):
    side: Literal['BID', 'ASK']
    price: float
    size: float
    notional: float
    distance_percent: float
    relative_size: float
    first_seen: datetime
    last_seen: datetime
    lifetime: float
    status: Literal['APPEARED', 'PERSISTENT', 'MOVED', 'DISAPPEARED']
    change_state: str = 'APPEARED'


class DepthWindow(Model):
    percent: float
    bid_depth: float
    ask_depth: float
    imbalance: float | None
    complete: bool


class BookSnapshot(Model):
    symbol: str
    timestamp: datetime | None = None
    valid: bool = False
    data_quality: DataQuality = DataQuality.INITIALIZING
    reason: str | None = None
    update_id: int | None = None
    sequence: int | None = None
    best_bid: float | None = None
    best_ask: float | None = None
    spread: float | None = None
    spread_percent: float | None = None
    bids: list[tuple[float, float]] = Field(default_factory=list)
    asks: list[tuple[float, float]] = Field(default_factory=list)
    windows: list[DepthWindow] = Field(default_factory=list)
    walls: list[Wall] = Field(default_factory=list)
    state: str = 'UNSTABLE'
    added_notional: float = 0
    removed_notional: float = 0


class TradeBin(Model):
    lower: float
    upper: float
    center: float
    volume: float
    total_volume: float
    buy_volume: float
    sell_volume: float
    delta: float
    delta_percent: float | None


class TradeProfile(Model):
    method: Literal['TRADE_BASED'] = 'TRADE_BASED'
    profile: str
    bins: list[TradeBin] = Field(default_factory=list)
    poc: float | None = None
    vah: float | None = None
    val: float | None = None
    hvns: list[float] = Field(default_factory=list)
    lvns: list[float] = Field(default_factory=list)
    total_volume: float = 0
    profile_start: datetime | None = None
    profile_end: datetime | None = None
    value_area_fraction: float = .7
    confirmed: bool = False
    complete: bool = False
    coverage_note: str = 'Observed public trades only; unobserved history is not reconstructed'


class OrderFlowSnapshot(Model):
    symbol: str
    interval: str
    timestamp: datetime
    status: str
    data_quality: DataQuality = DataQuality.INITIALIZING
    data_continuity: Literal['COMPLETE','GAPPED','INITIALIZING'] = 'INITIALIZING'
    observation_gaps: list[ObservationGap] = Field(default_factory=list)
    session_complete: bool = False
    observed_since: datetime | None = None
    last_trade: datetime | None = None
    gaps: int = 0
    rejected_late_trades: int = 0
    duplicate_trades: int = 0
    bucket: FlowBucket | None = None
    current_cvd: float | None = None
    rolling_cvd: float | None = None
    cvd_change_1m: float | None = None
    cvd_change_5m: float | None = None
    cvd_change_15m: float | None = None
    latest_cvd_divergence: Divergence | None = None
    aggression_state: str = 'UNDEFINED'
    cvd_state: str = 'UNDEFINED'
    book: BookSnapshot
    trade_volume_profile_summary: TradeProfile | None = None
    error: str | None = None
