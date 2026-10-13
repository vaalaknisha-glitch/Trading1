from datetime import datetime
from typing import Literal
from enum import StrEnum
from pydantic import Field, field_validator, AliasChoices
from backend.orderflow.models import Model,DataQuality
from backend.market.models import utc_datetime


class Observation(Model):
    timestamp: datetime
    value: float
    secondary: float | None = None
    _utc = field_validator('timestamp', mode='before')(utc_datetime)


class Statistics(Model):
    value: float | None = None
    previous: float | None = None
    change: float | None = None
    change_percent: float | None = None
    mean: float | None = None
    std: float | None = None
    zscore: float | None = None
    percentile: float | None = None
    samples: int = 0
    state: str = 'UNDEFINED'
    intensity: str = 'NORMAL'
    change_5m: float | None = None
    change_15m: float | None = None
    change_1h: float | None = None
    change_4h: float | None = None
    acceleration: float | None = None


class LiquidatedPositionSide(StrEnum):
    LONG = 'LONG'
    SHORT = 'SHORT'


class Liquidation(Model):
    symbol: str
    timestamp: datetime
    side: LiquidatedPositionSide = Field(validation_alias=AliasChoices('side','liquidated_side'),serialization_alias='liquidated_side')
    exchange_side: Literal['Buy', 'Sell']
    price: float = Field(gt=0)
    size: float = Field(gt=0,validation_alias=AliasChoices('size','quantity'),serialization_alias='quantity')
    notional: float = Field(gt=0)
    event_id: str
    _utc = field_validator('timestamp', mode='before')(utc_datetime)


class LiquidationBucket(Model):
    timestamp: datetime
    long_notional: float = 0
    short_notional: float = 0
    long_count: int = 0
    short_count: int = 0


class LiquidationCluster(Model):
    lower: float
    upper: float
    start: datetime
    end: datetime
    side: str
    size: float
    notional: float
    count: int
    classification: str | None = None
    notional_zscore: float | None = None


class LiquidationSnapshot(Model):
    data_quality: DataQuality = DataQuality.INITIALIZING
    imbalance: float | None = None
    observed_since: datetime | None = None
    windows: dict[str, LiquidationBucket] = Field(default_factory=dict)
    zscore: float | None = None
    intensity: str = 'UNDEFINED'
    state: str = 'UNDEFINED'
    event: str | None = None
    side: str | None = None
    clusters: list[LiquidationCluster] = Field(default_factory=list)
    series: list[LiquidationBucket] = Field(default_factory=list)
    complete: bool = False


class DerivativesSnapshot(Model):
    data_quality: dict[str,DataQuality] = Field(default_factory=dict)
    funding_trend: str = 'UNDEFINED'
    seconds_until_funding: float | None = None
    symbol: str
    interval: str
    timestamp: datetime
    oi_timestamp: datetime | None = None
    funding_timestamp: datetime | None = None
    ratio_timestamp: datetime | None = None
    current_oi: float | None = None
    current_funding: float | None = None
    next_funding_time: datetime | None = None
    oi: Statistics = Field(default_factory=Statistics)
    funding: Statistics = Field(default_factory=Statistics)
    long_ratio: float | None = None
    short_ratio: float | None = None
    long_short_ratio: float | None = None
    ratio_changes: dict[str, float | None] = Field(default_factory=dict)
    positioning_state: str = 'UNDEFINED'
    price_oi_state: str = 'UNDEFINED'
    participation_state: str = 'UNDEFINED'
    liquidations: LiquidationSnapshot = Field(default_factory=LiquidationSnapshot)
    errors: dict[str,str] = Field(default_factory=dict)
