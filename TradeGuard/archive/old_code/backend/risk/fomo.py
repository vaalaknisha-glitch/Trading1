from .models import BehaviorResult

def detect(decision,config):
    if decision is None:return BehaviorResult(state='UNAVAILABLE',evidence=('Market decision unavailable',))
    evidence=[];entry=decision.entry_score;g=decision.geometry
    if entry is not None and entry<config.fomo_entry_score:evidence.append('POOR_ENTRY_SCORE')
    ext=g.get('extension_atr');moved=g.get('distance_from_confirmation_atr')
    if ext is not None and ext>=config.fomo_extension_atr:evidence.append('ATR_EXTENSION')
    if moved is not None and moved>=config.fomo_confirmation_atr:evidence.append('DISTANCE_FROM_CONFIRMATION')
    if g.get('distance_from_vwap_atr') is not None and g['distance_from_vwap_atr']>=config.fomo_vwap_atr:evidence.append('VWAP_EXTENSION')
    if g.get('recent_impulse_atr') is not None and g['recent_impulse_atr']>=config.fomo_impulse_atr:evidence.append('LARGE_RECENT_IMPULSE')
    if decision.market_regime in {'PARABOLIC','CLIMAX','POST_CLIMAX'}:evidence.append(decision.market_regime)
    if g.get('reward_risk') is not None and g['reward_risk']<config.profile.minimum_reward_risk:evidence.append('RR_DETERIORATION')
    extreme=ext is not None and ext>=config.fomo_extreme_atr
    high=bool(entry is not None and entry<config.fomo_entry_score or len(evidence)>=2)
    return BehaviorResult(score=100 if extreme else 70 if high else 30 if evidence else 0,state='EXTREME' if extreme else 'HIGH' if high else 'ELEVATED' if evidence else 'NONE',evidence=tuple(evidence),measurements={'entry_score':entry,'extension_atr':ext,'distance_from_confirmation_atr':moved,'reward_risk':g.get('reward_risk'),'distance_from_vwap_atr':g.get('distance_from_vwap_atr'),'bars_since_confirmation':g.get('bars_since_confirmation'),'recent_impulse_atr':g.get('recent_impulse_atr')})
