"""Frozen V1 evidence/actionability contract, separate from the live Decision Engine."""
from typing import Literal
from pydantic import Field
from backend.patterns.models import DecisionSnapshot, EvidenceQuality, HardGateResult, ScoreResult
from backend.patterns.quality import assess
from backend.patterns.common import direction
from backend.scoring.evidence import collect, sign
from backend.scoring.scores import weighted, setup_score, opposing_levels, nearest_opposing, directional_geometry
from backend.scoring.engine import CONTEXT_ONLY
from backend.orderflow.models import BookSnapshot, DataQuality
from backend.derivatives.models import LiquidationSnapshot

PROFILE = 'HISTORICAL_CORE_V1'
WARNING = 'Historical Core V1 is not equivalent to the current live TradeGuard strategy.'
REQUIRED = ('candles', 'structure', 'mtf', 'oi', 'ratio', 'order_flow')
UNAVAILABLE = ('orderbook', 'walls', 'funding', 'liquidations', 'session_rolling_cvd', 'cvd_divergence', 'trade_volume_profile')
EXCLUDED_PATTERNS = {'LIQUIDATION_REVERSAL', 'CVD_DIVERGENCE'}


class ResearchDecision(DecisionSnapshot):
    profile: Literal['HISTORICAL_CORE_V1'] = PROFILE
    research_profile: Literal['HISTORICAL_CORE_V1'] = PROFILE
    coverage_flags: dict[str, str] = Field(default_factory=dict)
    note: str = WARNING


def sanitize(flow, derivatives):
    """Never read book attributes, liquidation amounts or live funding values."""
    if flow is not None:
        flow = flow.model_copy(update={'book': BookSnapshot(symbol=flow.symbol, data_quality='UNAVAILABLE',
            reason='UNAVAILABLE_FOR_RESEARCH'), 'rolling_cvd': None, 'latest_cvd_divergence': None,
            'trade_volume_profile_summary': None})
    if derivatives is not None:
        derivatives = derivatives.model_copy(update={'current_funding': None, 'next_funding_time': None,
            'seconds_until_funding': None, 'liquidations': LiquidationSnapshot(data_quality='UNAVAILABLE'),
            'data_quality': {**derivatives.data_quality, 'funding': DataQuality.UNAVAILABLE, 'current_ticker': DataQuality.UNAVAILABLE}})
    return flow, derivatives


def quality_contract(frame, config):
    original = assess(frame, config)
    sources = {k: original.sources[k] for k in REQUIRED}
    sources.update({k: 'UNAVAILABLE_FOR_RESEARCH' for k in UNAVAILABLE})
    d = frame.derivatives
    sources['funding_settlement'] = ('SETTLEMENT_ONLY' if d and d.funding_timestamp and
        d.funding_timestamp <= frame.timestamp and d.funding.value is not None else 'UNAVAILABLE')
    missing = {k: sources[k] for k in REQUIRED if sources[k] != 'READY'}
    disabled = {**missing, **{k: 'UNAVAILABLE_FOR_RESEARCH' for k in UNAVAILABLE}}
    return EvidenceQuality(state='UNUSABLE' if 'candles' in missing else 'COMPLETE' if not missing else 'PARTIAL',
        coverage=(len(REQUIRED)-len(missing))/len(REQUIRED), sources=sources, disabled=disabled,
        reasons=tuple(f'{k}: {v}' for k,v in disabled.items()))


def core_entry(frame, pattern, config, price=None):
    """V1 entry contract: unchanged location/geometry deductions; spread earns no 20 points.

    Fixed original 100 denominator, maximum 80. Missing spread is not a zero spread
    observation. No model is passed to live entry_score pretending a book exists.
    """
    price = frame.candle.close if price is None else price
    atr = frame.indicators.volatility.atr; ema = frame.indicators.trend.ema_20
    stop = pattern.invalidation_level if pattern else None
    geometry = dict(price=price, invalidation=stop, risk_atr=None, reward_risk=None,
        extension_atr=abs(price-ema)/atr if atr and ema else None, target=None)
    reason = 'HISTORICAL_CORE_V1: 80/100 available entry points; spread 20 unavailable, not renormalized'
    if not atr or ema is None or not pattern or stop is None:
        return None, 'NO_ENTRY', geometry, reason
    side = sign(pattern.direction); risk = (price-stop)*side
    if risk <= 0: return 0, 'NO_ENTRY', geometry, 'Price beyond structural invalidation'
    nearest = nearest_opposing(opposing_levels(frame.market, side), price, side)
    if nearest is None: return None, 'NO_ENTRY', geometry, 'No known opposing level'
    target = nearest[0]; _, _, rr = directional_geometry(price, stop, target, side)
    ext = geometry['extension_atr']
    moved = abs(price-pattern.reference_price)/atr if pattern.reference_price is not None else None
    geometry.update(target=target, risk_atr=risk/atr, reward_risk=rr, distance_from_confirmation_atr=moved)
    value = 80-min(70,ext/config.extreme_atr*70)-min(20,max(0,risk/atr-1)*10)-min(30,max(0,config.min_rr-rr)*20)
    if moved is not None: value -= min(20,max(0,moved-1)*10)
    if frame.market.volatility_state == 'EXTREME': value -= 20
    value = round(max(0,value),2)
    state = 'CHASE' if ext>=config.chase_atr else 'LATE' if ext>=config.extended_atr else 'GOOD' if value>=config.entry_good else 'ACCEPTABLE' if value>=config.entry_acceptable else 'POOR'
    return value, state, geometry, reason


def contract_gates(frame, quality, geometry, config):
    out = []
    def add(code,effect,reason): out.append(HardGateResult(code=code,effect=effect,reason=reason))
    for key in REQUIRED:
        if key in quality.disabled: add('CORE_'+key.upper()+'_UNAVAILABLE','NO_ENTRY',quality.disabled[key])
    # Explicit V1 risk contract: same candle/geometry restrictions as live.
    if geometry.get('extension_atr') is not None and geometry['extension_atr']>=config.extreme_atr:
        add('EXTREME_EXTENSION','WAIT','Price too extended')
    if frame.market.regime=='PARABOLIC': add('PARABOLIC_MARKET','WAIT','Parabolic expansion')
    if frame.market.regime in {'CLIMAX','POST_CLIMAX'}: add('CLIMAX_ACTIVE','WAIT','Climax context')
    if frame.market.volatility_state=='EXTREME': add('VOLATILITY_SHOCK','WAIT','Extreme volatility')
    if geometry.get('reward_risk') is not None and geometry['reward_risk']<config.min_rr:
        add('POOR_RR_GEOMETRY','SKIP','Insufficient reward/risk to nearest opposing level')
    return tuple(out)


def decide_core(frame, patterns, config, *, entry_frame=None, entry_interval='5'):
    flow, derivatives = sanitize(frame.flow, frame.derivatives)
    frame = frame.model_copy(update={'flow':flow,'derivatives':derivatives,'live_book_as_of':None})
    entry_frame = (entry_frame or frame).model_copy(update={'flow':flow,'derivatives':derivatives,'live_book_as_of':None})
    quality = quality_contract(frame,config); groups = collect(frame,quality,config)
    eligible = []
    for p in patterns:
        if p.timestamp>frame.timestamp or (p.confirmed_at and p.confirmed_at>frame.timestamp): continue
        if p.pattern_type in EXCLUDED_PATTERNS: continue
        if p.pattern_type=='OI_EXPANSION' and 'oi' in quality.disabled: continue
        p = p.model_copy(update={'data_quality':quality})
        eligible.append(p.model_copy(update={'quality':setup_score(p,groups,config).value}))
    candidate = max((p for p in eligible if p.pattern_type not in CONTEXT_ONLY and p.state not in {'INVALIDATED','WEAKENING'}),
        key=lambda p:(p.state=='CONFIRMED',p.quality or 0,p.timestamp),default=None)
    d = candidate.direction if candidate else direction(frame.market.structure_state)
    market = weighted(groups,config.group_weights,d,config); setup = setup_score(candidate,groups,config)
    entry, state, geometry, reason = core_entry(entry_frame,candidate,config)
    gates = contract_gates(frame,quality,geometry,config)
    opportunity = 'WATCH' if not candidate else 'WAIT_FOR_CONFIRMATION'
    # Reversal's separate live-flow progression is outside V1. Never confirm a
    # reversal watch as an actionable setup without that missing contract.
    if candidate and candidate.pattern_type=='REVERSAL_WATCH': opportunity='REVERSAL_WATCH'
    elif candidate and candidate.state=='CONFIRMED':
        if state in {'CHASE','LATE','POOR'}: opportunity='WAIT_FOR_BETTER_ENTRY'
        elif setup.value is not None and setup.value>=config.setup_valid and entry is not None and entry>=config.entry_acceptable:
            opportunity='STRONG_SETUP' if setup.value>=config.setup_strong else 'VALID_SETUP'
    elif candidate and candidate.pattern_type=='BREAKOUT_RETEST': opportunity='WAIT_FOR_RETEST'
    if any(g.effect=='WAIT' for g in gates): opportunity='WAIT_FOR_CONFIRMATION'
    if any(g.effect=='SKIP' for g in gates): opportunity='SKIP'
    if (candidate and candidate.state=='CONFIRMED' and state=='NO_ENTRY') or any(g.effect=='NO_ENTRY' for g in gates): opportunity='NO_ENTRY'
    return ResearchDecision(symbol=frame.candle.symbol,timestamp=frame.timestamp,setup_interval=frame.candle.interval,
        entry_interval=entry_interval,direction=d,market_score=market.value,setup_score=setup.value,entry_score=entry,entry_state=state,
        reversal_watch_score=None,reversal_confirmation_score=None,reversal_stage='UNAVAILABLE_FOR_RESEARCH',
        opportunity_state=opportunity,detected_patterns=tuple(eligible),market_regime=frame.market.regime,
        multi_timeframe_context=frame.mtf,hard_gates=gates,evidence_for=tuple(r for g in groups if g.available and g.value*sign(d)>0 for r in g.reasons),
        evidence_against=quality.reasons+tuple(g.reason for g in gates),waiting_for=tuple(candidate.required_missing_confirmations) if candidate else ('Confirmed structural setup',),
        invalidation_level=candidate.invalidation_level if candidate else None,important_levels=candidate.important_levels if candidate else (),
        data_quality=quality,confidence='LOW',classification_confidence=0,groups=groups,
        score_details={'market':market,'setup':setup,'entry':ScoreResult(value=entry,coverage=.8 if entry is not None else 0,
            missing_groups=('LIVE_SPREAD',),explanation=reason)},geometry=geometry,coverage_flags=quality.sources)
