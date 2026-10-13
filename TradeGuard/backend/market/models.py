"""Typed, exchange-neutral market data models."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_datetime(value: datetime | int | float | str) -> datetime:
    if isinstance(value, (int, float)):
        # Bybit timestamps are milliseconds since Unix epoch.
        value = datetime.fromtimestamp(value / 1000, tz=timezone.utc)
    elif isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class InstrumentStatus(StrEnum):
    TRADING = "Trading"
    PRE_LAUNCH = "PreLaunch"
    SETTLE = "Settle"
    OFFLINE = "Offline"


class Instrument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str
    base_coin: str | None = None
    quote_coin: str = "USDT"
    settle_coin: str | None = None
    status: InstrumentStatus = InstrumentStatus.TRADING
    contract_type: str | None = None
    tick_size: Decimal | None = None
    qty_step: Decimal | None = None


class Candle(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str
    interval: str
    timestamp: datetime = Field(description="Candle open time in UTC")
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float | None = None
    confirmed: bool = True

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: datetime | int | float | str) -> datetime:
        return utc_datetime(value)


class Ticker(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str
    timestamp: datetime
    last_price: float
    bid_price: float | None = None
    ask_price: float | None = None
    mark_price: float | None = None
    index_price: float | None = None
    change_24h: float | None = None
    volume_24h: float | None = None
    turnover_24h: float | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: datetime | int | float | str) -> datetime:
        return utc_datetime(value)

