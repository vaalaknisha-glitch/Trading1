"""Typed numeric facts, grouped by correlated information family. No votes."""
from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, ConfigDict


class IndicatorGroup(StrEnum):
    TREND = 'TREND'
    MOMENTUM = 'MOMENTUM'
    VOLATILITY = 'VOLATILITY'
    VOLUME = 'VOLUME'


class NumericModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)


class TrendIndicators(NumericModel):
    ema_9: float | None = None
    ema_20: float | None = None
    ema_50: float | None = None
    ema_100: float | None = None
    ema_200: float | None = None
    sma_50: float | None = None
    sma_200: float | None = None
    supertrend: float | None = None
    adx: float | None = None
    plus_di: float | None = None
    minus_di: float | None = None


class MomentumIndicators(NumericModel):
    rsi: float | None = None
    stoch_rsi_k: float | None = None
    stoch_rsi_d: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_histogram: float | None = None
    cci: float | None = None
    roc: float | None = None
    williams_r: float | None = None
    mfi: float | None = None


class VolatilityIndicators(NumericModel):
    atr: float | None = None
    atr_percent: float | None = None
    bb_upper: float | None = None
    bb_middle: float | None = None
    bb_lower: float | None = None
    bb_width: float | None = None
    keltner_upper: float | None = None
    keltner_middle: float | None = None
    keltner_lower: float | None = None
    donchian_high: float | None = None
    donchian_low: float | None = None


class VolumeIndicators(NumericModel):
    volume: float | None = None
    volume_sma: float | None = None
    relative_volume: float | None = None
    volume_zscore: float | None = None
    obv: float | None = None
    cmf: float | None = None
    vwap: float | None = None


class IndicatorSnapshot(NumericModel):
    symbol: str
    interval: str
    timestamp: datetime
    close: float
    confirmed: bool
    bars_processed: int
    history_start: datetime
    vwap_session_complete: bool
    trend: TrendIndicators
    momentum: MomentumIndicators
    volatility: VolatilityIndicators
    volume: VolumeIndicators


GROUP_MODELS = {
    IndicatorGroup.TREND: TrendIndicators,
    IndicatorGroup.MOMENTUM: MomentumIndicators,
    IndicatorGroup.VOLATILITY: VolatilityIndicators,
    IndicatorGroup.VOLUME: VolumeIndicators,
}
