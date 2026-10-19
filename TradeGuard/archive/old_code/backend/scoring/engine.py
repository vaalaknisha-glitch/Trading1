from backend.patterns.models import DecisionSnapshot,ScoreResult
from backend.patterns.common import Context,direction
from backend.patterns.quality import assess
from backend.patterns.reversal import progression
from .evidence import collect,sign
from .scores import weighted,setup_score,entry_score
from .gates import hard_gates

CONTEXT_ONLY={'VOLUME_EXPANSION','OI_EXPANSION','CVD_DIVERGENCE'}

def decide(frame,patterns,history,config,*,entry_interval='5',price=None,entry_frame=None):
    quality=assess(frame,config);groups=collect(frame,quality,config)
    eligible=[];inactive=[]
    for p in patterns:
        if p.state in {'INVALIDATED','WEAKENING'}:
            inactive.append(p.model_copy(update={'data_quality':quality}));continue
        required={'OI_EXPANSION':'oi','CVD_DIVERGENCE':'order_flow','LIQUIDATION_REVERSAL':'liquidations'}.get(p.pattern_type)
        if required and required in quality.disabled:continue
        p=p.model_copy(update={'data_quality':quality})
        score=setup_score(p,groups,config)
        eligible.append(p.model_copy(update={'quality':score.value}))
    candidate=max((p for p in eligible if p.pattern_type not in CONTEXT_ONLY),key=lambda p:(p.state=='CONFIRMED',p.quality or 0,p.timestamp),default=None)
    d=candidate.direction if candidate else direction(frame.market.structure_state)
    market=weighted(groups,config.group_weights,d,config);setup=setup_score(candidate,groups,config)
    entry,entry_state,geometry,entry_reason=entry_score(entry_frame or frame,candidate,quality,config,price)
    gates=hard_gates(frame,quality,entry,geometry,config)
    _,watch,confirmed,reversal_stage,_,_=progression(Context(frame,list(history),config,quality))
    if quality.state=='UNUSABLE':watch=confirmed=None;reversal_stage='UNAVAILABLE'
    support=[r for g in groups if g.available and g.value*sign(d)>0 for r in g.reasons]
    against=[r for g in groups if g.available and g.value*sign(d)<0 for r in g.reasons]+list(quality.reasons)
    waiting=list(candidate.required_missing_confirmations) if candidate else ['A confirmed structural setup']
    if candidate:support+=list(candidate.evidence_for);against+=list(candidate.evidence_against)
    if entry is None:waiting.append(entry_reason)
    if frame.mtf.missing:waiting.append('Missing MTF: '+', '.join(frame.mtf.missing))
    against.extend(frame.mtf.conflicts)
    opportunity='WATCH'
    if not candidate:opportunity='WATCH'
    elif candidate.pattern_type=='REVERSAL_WATCH' and reversal_stage!='REVERSAL_CONFIRMED':opportunity='REVERSAL_WATCH'
    elif candidate.state!='CONFIRMED':opportunity='WAIT_FOR_RETEST' if candidate.pattern_type=='BREAKOUT_RETEST' else 'WAIT_FOR_CONFIRMATION'
    elif entry_state in {'CHASE','LATE','POOR'}:opportunity='WAIT_FOR_BETTER_ENTRY'
    elif setup.value is not None and setup.value>=config.setup_valid and entry is not None and entry>=config.entry_acceptable:opportunity='STRONG_SETUP' if setup.value>=config.setup_strong else 'VALID_SETUP'
    else:opportunity='WAIT_FOR_CONFIRMATION'
    if any(g.effect=='WAIT' for g in gates):opportunity='WAIT_FOR_BETTER_ENTRY' if any(g.code in {'EXTREME_EXTENSION','PARABOLIC_MARKET','CLIMAX_ACTIVE'} for g in gates) else 'WAIT_FOR_CONFIRMATION'
    if any(g.effect=='SKIP' for g in gates):opportunity='SKIP'
    if (candidate and candidate.state=='CONFIRMED' and entry_state=='NO_ENTRY') or any(g.effect=='NO_ENTRY' for g in gates):opportunity='NO_ENTRY'
    against.extend(g.reason for g in gates)
    independent=[g for g in groups if g.available]
    agreement=sum(1 for g in independent if g.value*sign(d)>0)/len(independent) if independent else 0
    consistency=sum(direction(f.market.structure_state)==d for f in history[-5:])/len(history[-5:]) if history else 0
    confidence=round(100*quality.coverage*(.5*agreement+.25*min(1,len(independent)/config.min_independent_groups)+.25*consistency),1)
    label='HIGH' if confidence>=config.confidence_high else 'MEDIUM' if confidence>=config.confidence_medium else 'LOW'
    return DecisionSnapshot(symbol=frame.candle.symbol,timestamp=frame.timestamp,setup_interval=frame.candle.interval,entry_interval=entry_interval,direction=d,
        market_score=market.value,setup_score=setup.value,entry_score=entry,entry_state=entry_state,reversal_watch_score=watch,reversal_confirmation_score=confirmed,reversal_stage=reversal_stage,
        opportunity_state=opportunity,detected_patterns=tuple(eligible+inactive),market_regime=frame.market.regime,multi_timeframe_context=frame.mtf,hard_gates=gates,
        evidence_for=tuple(dict.fromkeys(support)),evidence_against=tuple(dict.fromkeys(against)),waiting_for=tuple(dict.fromkeys(waiting)),
        invalidation_level=candidate.invalidation_level if candidate else None,important_levels=candidate.important_levels if candidate else (),data_quality=quality,confidence=label,classification_confidence=confidence,
        groups=groups,score_details={'market':market,'setup':setup,'entry':ScoreResult(value=entry,coverage=1 if entry is not None else 0,explanation=entry_reason)},geometry=geometry)
