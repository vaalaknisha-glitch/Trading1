"""Deterministic descriptions. Thresholds are documented heuristics, not scores."""
from backend.indicators.models import IndicatorSnapshot
from .models import Distance, PricePositionSnapshot, StructureSnapshot, StructureConfig


def distance(close,reference,atr):
    if reference is None:return Distance()
    delta=close-reference
    return Distance(reference=reference,absolute=delta,percent=100*delta/abs(reference) if reference else None,atr=delta/atr if atr else None)


def extension(value,thresholds):
    if value is None:return 'UNDEFINED'
    value=abs(value)
    a,b,c=thresholds
    return 'EXTREME' if value>=c else 'HIGHLY_EXTENDED' if value>=b else 'EXTENDED' if value>=a else 'NORMAL'


def price_position(ind:IndicatorSnapshot,s:StructureSnapshot,config:StructureConfig):
    close=ind.close;atr=ind.volatility.atr
    support=max((z.upper_bound for z in s.support_zones if z.upper_bound<=close),default=None)
    resistance=min((z.lower_bound for z in s.resistance_zones if z.lower_bound>=close),default=None)
    protected=s.protected_low or s.protected_high
    active=s.active_range
    ema20=distance(close,ind.trend.ema_20,atr)
    return PricePositionSnapshot(ema20=ema20,ema50=distance(close,ind.trend.ema_50,atr),
        ema200=distance(close,ind.trend.ema_200,atr),vwap=distance(close,ind.volume.vwap,atr),
        nearest_support=distance(close,support,atr),nearest_resistance=distance(close,resistance,atr),
        protected_level=distance(close,protected.price if protected else None,atr),
        range_midpoint=distance(close,active.range_mid if active else None,atr),
        range_high=distance(close,active.range_high if active else None,atr),range_low=distance(close,active.range_low if active else None,atr),
        extension_state=extension(ema20.atr,config.extension_thresholds))


def describe(ind:IndicatorSnapshot,previous:IndicatorSnapshot|None,s:StructureSnapshot,position:PricePositionSnapshot,
             atr_baseline:float|None,previous_regime:str,candle_body:float):
    rsi=ind.momentum.rsi
    rvol=ind.volume.relative_volume
    prior_rvol=previous.volume.relative_volume if previous else None
    momentum='UNDEFINED'
    if rsi is not None:
        magnitude=abs(rsi-50)
        prior=abs(previous.momentum.rsi-50) if previous and previous.momentum.rsi is not None else None
        momentum='COOLING' if prior is not None and prior-magnitude>=3 else 'STRONG' if magnitude>=15 else 'WEAK' if magnitude<=5 else 'NORMAL'
    ratio=ind.volatility.atr/atr_baseline if ind.volatility.atr is not None and atr_baseline else None
    volatility='UNDEFINED' if ratio is None else 'EXTREME' if ratio>=2.5 else 'HIGH' if ratio>=1.5 else 'LOW' if ratio<.75 else 'NORMAL'
    volume='UNDEFINED'
    if rvol is not None:
        volume='EXPANDING' if rvol>=1.5 else 'DECLINING_AFTER_EXPANSION' if prior_rvol is not None and prior_rvol>=1.5 else 'LOW' if rvol<.5 else 'DECLINING' if prior_rvol is not None and prior_rvol-rvol>=.2 else 'NORMAL'
    trend=str(s.trend_state)
    phase='RANGING' if s.active_range else 'TRENDING' if 'BULLISH' in trend or 'BEARISH' in trend else 'TRANSITION' if s.last_choch or trend=='RANGE' else 'UNDEFINED'
    ext=position.extension_state
    z=ind.volume.volume_zscore
    body_atr=candle_body/ind.volatility.atr if ind.volatility.atr else 0
    latest_break=any(e.type in {'BOS','RANGE_BREAK'} and e.timestamp==s.confirmed_candle_timestamp==ind.timestamp for e in s.recent_events[-10:])
    if z is not None and z>=3 and ext=='EXTREME':regime='CLIMAX';reason='volume_zscore >= 3 and extension >= 4 ATR'
    elif previous_regime=='CLIMAX':regime='POST_CLIMAX';reason='First candle after CLIMAX'
    elif latest_break:regime='BREAKOUT';reason='Confirmed structure/range break on this candle'
    elif ext=='EXTREME' and trend.startswith('STRONG_'):regime='PARABOLIC';reason='Strong pivot sequence and extreme extension'
    elif body_atr>=1.5 and rvol is not None and rvol>=1.5:regime='IMPULSE';reason='Body >= 1.5 ATR and RVOL >= 1.5'
    elif phase=='RANGING' and volatility=='LOW':regime='COMPRESSION';reason='Confirmed range and ATR ratio < .75'
    elif volatility in {'HIGH','EXTREME'} and volume=='EXPANDING':regime='EXPANSION';reason='Elevated ATR and RVOL'
    elif position.ema20.absolute is not None and (('BULLISH' in trend and position.ema20.absolute<0) or ('BEARISH' in trend and position.ema20.absolute>0)):
        regime='PULLBACK';reason='Price across EMA20 against confirmed structural trend'
    elif phase=='RANGING':regime='CONSOLIDATION';reason='Active confirmed range'
    elif phase=='UNDEFINED':regime='BASE';reason='Insufficient directional structure'
    else:regime='TRANSITION';reason='No more specific conservative regime rule applies'
    return dict(momentum_state=momentum,volatility_state=volatility,volume_state=volume,market_phase=phase,regime=regime,reasons=(reason,))
