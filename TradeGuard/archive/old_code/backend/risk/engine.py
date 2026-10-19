from .models import TradePermissionResult
from .position_size import calculate
from . import anti_tilt,fomo,revenge,overtrading,limits

def check_trade(plan,profile,session,trades,decision,config,now):
    sizing=None;blocks=[];waiting=[];warnings=[]
    if profile.account_equity is None:blocks.append('ACCOUNT_EQUITY_REQUIRED')
    else:
        try:sizing=calculate(profile.account_equity,plan.planned_entry,plan.stop_loss,plan.risk_pct,plan.target_1,plan.direction)
        except ValueError as exc:blocks.append(str(exc))
    f=fomo.detect(decision,config.model_copy(update={'profile':profile}));r=revenge.detect(trades,plan,sizing,now,config);o=overtrading.detect(session,profile,config)
    behavior=anti_tilt.evaluate(session,profile,r,o,f)
    blocks+=limits.check(profile,session,sizing,plan,behavior)
    if f.state in {'HIGH','EXTREME'}:waiting.append('FOMO_RISK: improve current entry')
    if decision is None:waiting.append('MARKET_DATA_UNAVAILABLE')
    else:
        current=decision.geometry.get('price')
        if current and abs(plan.planned_entry-current)/current*100>config.planned_price_deviation_pct:waiting.append('PLANNED_ENTRY_DIFFERS_FROM_CURRENT_MARKET')
        if decision.setup_score is None or decision.setup_score<profile.minimum_setup_score:waiting.append('SETUP_NOT_READY')
        if decision.entry_score is None or decision.entry_score<profile.minimum_entry_score:waiting.append('ENTRY_NOT_READY')
        waiting.extend(g.code for g in decision.hard_gates)
        if decision.direction not in {'NEUTRAL','BULLISH' if plan.direction=='LONG' else 'BEARISH'}:waiting.append('PLAN_DIRECTION_DIFFERS_FROM_SETUP')
        if decision.data_quality.state not in {'COMPLETE','GOOD'}:warnings.append('PARTIAL_MARKET_EVIDENCE')
    if behavior.state!='NORMAL':warnings.extend(behavior.evidence)
    if sizing and profile.account_equity and sizing.position_notional/profile.account_equity>profile.maximum_allowed_leverage:warnings.append('INFORMATIONAL_LEVERAGE_LIMIT')
    if profile.strict_mode and behavior.state=='HIGH':waiting.append('STRICT_MODE_BEHAVIOR_REVIEW')
    state='BLOCKED' if blocks else 'WAIT' if waiting else 'ALLOWED_WITH_WARNING' if warnings else 'ALLOWED'
    return TradePermissionResult(state=state,sizing=sizing,trader_risk=behavior,fomo=f,revenge=r,overtrading=o,blocks=tuple(blocks),warnings=tuple(dict.fromkeys(warnings)),waiting_for=tuple(dict.fromkeys(waiting)),market_setup_score=decision.setup_score if decision else None,market_entry_score=decision.entry_score if decision else None,data_quality=decision.data_quality.state if decision else 'UNAVAILABLE')
