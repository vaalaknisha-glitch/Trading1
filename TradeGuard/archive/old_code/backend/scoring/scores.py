from backend.patterns.models import ScoreResult
from .evidence import sign

def opposing_levels(market, side):
    """Existing Entry Engine target universe, with source IDs for consumers."""
    s=market.structure;profile=market.volume_profile
    levels=[(z.lower_bound,'RESISTANCE_ZONE:'+z.id) for z in s.resistance_zones] if side>0 else [(z.upper_bound,'SUPPORT_ZONE:'+z.id) for z in s.support_zones]
    levels += [(x,source) for x,source in [(profile.poc,'PROFILE_POC'),(profile.vah,'PROFILE_VAH'),(profile.val,'PROFILE_VAL'),(s.previous_day_high if side>0 else s.previous_day_low,'PREVIOUS_DAY_HIGH' if side>0 else 'PREVIOUS_DAY_LOW')] if x is not None]
    return levels

def nearest_opposing(levels, price, side):
    return min((item for item in levels if (item[0]-price)*side>0),key=lambda item:abs(item[0]-price),default=None)

def directional_geometry(entry, stop, target, side):
    risk=(entry-stop)*side;reward=(target-entry)*side
    return (risk,reward,reward/risk) if risk>0 and reward>0 else None

def weighted(groups,weights,direction,config,overrides=None):
    lookup={g.group:g for g in groups};contributions={};missing=[];available=0
    for key,weight in weights.items():
        group=lookup.get(key)
        if key in (overrides or {}):value=overrides[key]
        elif group and group.available:value=(group.value*sign(direction)+1)/2
        else:missing.append(str(key));continue
        available+=weight;contributions[str(key)]=round(weight*value,4)
    coverage=available/sum(weights.values()) if sum(weights.values()) else 0
    value=round(sum(contributions.values()),2) if coverage>=config.min_score_coverage and direction!='NEUTRAL' else None
    return ScoreResult(value=value,coverage=coverage,contributions=contributions,missing_groups=tuple(missing),
        explanation='Full configured denominator; missing groups earn no points and remain missing. Not probability.' if value is not None else 'Insufficient directional evidence or available group weight')

def setup_score(pattern,groups,config):
    if not pattern:return ScoreResult(value=None,coverage=0,explanation='No recognizable setup')
    # Shape match uses pattern-specific structural/level evidence; extension belongs to ENTRY.
    stage={'CONFIRMED':1,'CONFIRMING':.65,'DEVELOPING':.4,'WEAKENING':.25,'INVALIDATED':0}[pattern.state]
    overrides={'STRUCTURE':stage}
    if pattern.important_levels:overrides['PRICE_LOCATION']=stage
    if pattern.pattern_type=='VOLUME_EXPANSION':overrides['VOLUME']=stage
    if pattern.pattern_type=='OI_EXPANSION':overrides['DERIVATIVES']=stage
    if pattern.pattern_type=='CVD_DIVERGENCE':overrides['ORDER_FLOW']=stage
    if pattern.pattern_type=='LIQUIDATION_REVERSAL':overrides['DERIVATIVES']=stage
    if pattern.pattern_type in {'RANGE_BREAKOUT','VOLATILITY_COMPRESSION_BREAKOUT'}:overrides['VOLATILITY' if 'VOLATILITY' in pattern.pattern_type else 'MARKET_REGIME']=stage
    if pattern.data_quality.state=='UNUSABLE':overrides={}
    return weighted(groups,config.setup_group_weights[pattern.pattern_type],pattern.direction,config,overrides)

def entry_score(frame,pattern,quality,config,price=None):
    price=frame.candle.close if price is None else price
    atr=frame.indicators.volatility.atr;ema=frame.indicators.trend.ema_20
    invalidation=pattern.invalidation_level if pattern else None
    geometry={'price':price,'invalidation':invalidation,'risk_atr':None,'reward_risk':None,'extension_atr':abs(price-ema)/atr if atr and ema else None,'target':None}
    if not atr or ema is None or not pattern or invalidation is None or 'orderbook' in quality.disabled:
        return None,'NO_ENTRY',geometry,'Entry needs ATR, EMA20, structural invalidation and a live complete book window'
    side=sign(pattern.direction);risk=(price-invalidation)*side
    if risk<=0:return 0,'NO_ENTRY',geometry,'Price is beyond invalidation'
    nearest=nearest_opposing(opposing_levels(frame.market,side),price,side)
    if nearest is None:return None,'NO_ENTRY',geometry,'No known opposing level for reward/risk geometry'
    target=nearest[0];_,_,rr=directional_geometry(price,invalidation,target,side);extension=geometry['extension_atr']
    geometry.update(target=target,risk_atr=risk/atr,reward_risk=rr)
    moved=abs(price-pattern.reference_price)/atr if pattern.reference_price is not None else None
    geometry['distance_from_confirmation_atr']=moved
    spread=frame.flow.book.spread_percent
    if spread is None:return None,'NO_ENTRY',geometry,'Spread unavailable'
    value=100-min(70,extension/config.extreme_atr*70)-min(20,max(0,risk/atr-1)*10)-min(30,max(0,config.min_rr-rr)*20)-min(20,spread/config.max_spread_percent*20)
    if moved is not None:value-=min(20,max(0,moved-1)*10)
    if frame.market.volatility_state=='EXTREME':value-=20
    value=round(max(0,value),2)
    state='CHASE' if extension>=config.chase_atr else 'LATE' if extension>=config.extended_atr else 'GOOD' if value>=config.entry_good else 'ACCEPTABLE' if value>=config.entry_acceptable else 'POOR'
    return value,state,geometry,'Independent current location/spread/volatility/known-level geometry; no position sizing'
