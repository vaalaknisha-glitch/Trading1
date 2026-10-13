"""Immutable signal-time geometry. Decision remains the sole actionability authority."""
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal
from pydantic import BaseModel, ConfigDict
from backend.patterns.models import DecisionSnapshot, Frame
from backend.patterns.config import Phase5Config
from backend.scoring.scores import opposing_levels, nearest_opposing, directional_geometry
from .recorder import ShadowSignal

GeometryQuality = Literal['VALID', 'INVALID', 'INCOMPLETE']


class ShadowTradePlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
    signal_id: str
    symbol: str
    direction: Literal['LONG', 'SHORT']
    entry_type: Literal['EXACT', 'ZONE', 'RETEST', 'BREAKOUT_RETEST'] | None = None
    entry_price: float | None = None
    entry_zone_low: float | None = None
    entry_zone_high: float | None = None
    entry_source: str | None = None
    stop_price: float | None = None
    invalidation_source: str | None = None
    tp1: float | None = None
    tp1_source: str | None = None
    risk_per_unit: float | None = None
    reward_to_tp1: float | None = None
    rr_tp1: float | None = None
    created_at: datetime
    geometry_quality: GeometryQuality
    reasons: tuple[str, ...] = ()


def build_plan(signal: ShadowSignal, decision: DecisionSnapshot, frame: Frame | None,
               config: Phase5Config) -> ShadowTradePlan | None:
    side = 1 if signal.direction == 'LONG' else -1
    direction = 'BULLISH' if side == 1 else 'BEARISH'
    # Verify this is the final decision that actually produced this signal.
    if (decision.opportunity_state not in {'VALID_SETUP','STRONG_SETUP'} or decision.hard_gates
        or decision.entry_state not in {'GOOD','ACCEPTABLE'}
        or signal.decision_state != decision.opportunity_state or signal.entry_state != decision.entry_state
        or decision.direction != direction or decision.symbol != signal.symbol
        or decision.timestamp != signal.decision_at or decision.timestamp > signal.created_at
        or decision.setup_interval != signal.setup_timeframe or decision.entry_interval != signal.entry_timeframe):
        return None
    pattern = next((p for p in decision.detected_patterns if p.id == signal.setup_id), None)
    if (pattern is None or pattern.state != 'CONFIRMED' or pattern.direction != direction
        or pattern.confirmed_at is None or pattern.confirmed_at > signal.decision_at
        or pattern.timestamp > signal.decision_at):
        return None
    at = signal.decision_at
    values = dict(signal_id=signal.id, symbol=signal.symbol, direction=signal.direction,
                  created_at=signal.created_at, geometry_quality='INCOMPLETE')
    # A snapshot arriving after the signal cannot be used to reconstruct its plan.
    if (frame is None or not frame.candle.confirmed or frame.candle.symbol != signal.symbol
        or frame.candle.interval != signal.entry_timeframe or frame.timestamp > at
        or frame.market.timestamp > at or frame.market.structure.timestamp > at
        or frame.market.symbol != signal.symbol or frame.market.interval != signal.entry_timeframe
        or frame.market.structure.symbol != signal.symbol or frame.market.structure.interval != signal.entry_timeframe
        or frame.market.status != 'CONFIRMED' or frame.market.structure.status != 'CONFIRMED'
        or frame.candle.timestamp + timedelta(minutes=int(signal.entry_timeframe)) > at
        or frame.market.structure.confirmed_candle_timestamp is None):
        return ShadowTradePlan(**values, reasons=('CONFIRMED_CONTEXT_UNAVAILABLE',))
    s = frame.market.structure
    if s.confirmed_candle_timestamp > frame.candle.timestamp:
        return ShadowTradePlan(**values, reasons=('CONFIRMED_CONTEXT_UNAVAILABLE',))
    def valid_zone(z):
        return (not z.broken and z.touches >= 2 and z.first_seen <= z.last_seen <= frame.candle.timestamp
                and 0 < z.lower_bound <= z.upper_bound)
    supports = tuple(z for z in s.support_zones if valid_zone(z))
    resistances = tuple(z for z in s.resistance_zones if valid_zone(z))
    market = frame.market.model_copy(update={'structure':s.model_copy(update={
        'support_zones':supports, 'resistance_zones':resistances})})
    exact = signal.entry_price if signal.entry_price is not None else decision.geometry.get('entry_price')
    zone = signal.entry_zone
    if zone is None and decision.geometry.get('entry_zone_low') is not None and decision.geometry.get('entry_zone_high') is not None:
        zone = (decision.geometry['entry_zone_low'], decision.geometry['entry_zone_high'])
    source = 'EXPLICIT_ENTRY' if exact is not None else 'EXPLICIT_ZONE' if zone is not None else None
    entry_type = 'EXACT' if exact is not None else 'ZONE' if zone is not None else None
    reference = signal.reference_price
    if exact is None and zone is None and reference is not None:
        # Compatibility is explicit: a setup's important level must lie in the zone.
        compatible = [z for z in (supports if side>0 else resistances)
            if any(z.lower_bound <= level <= z.upper_bound for level in pattern.important_levels)
            and (z.lower_bound <= reference if side>0 else z.upper_bound >= reference)]
        if compatible:
            z = min(compatible, key=lambda z:(abs(z.center-reference), z.id))
            zone=(z.lower_bound,z.upper_bound);entry_type='RETEST'
            source=('SUPPORT_ZONE:' if side>0 else 'RESISTANCE_ZONE:')+z.id
        elif pattern.pattern_type == 'BREAKOUT_RETEST':
            event=s.last_bos
            level=event.broken_level if event and event.broken_level is not None else event.level if event else None
            if (event and event.confirmed and event.confirmation_timestamp <= frame.candle.timestamp
                and event.direction == direction and level in pattern.important_levels
                and (reference-level)*side >= 0):
                zone=(level,level);entry_type='BREAKOUT_RETEST';source='BREAKOUT_LEVEL:'+event.id
        if zone is None:
            # GOOD/ACCEPTABLE and final actionable decision, checked above.
            exact=reference;entry_type='EXACT';source='ENTRY_ENGINE_REFERENCE'
    values.update(entry_type=entry_type, entry_price=exact, entry_zone_low=zone[0] if zone else None,
                  entry_zone_high=zone[1] if zone else None, entry_source=source)
    stop = signal.stop if signal.stop is not None else signal.structural_invalidation
    stop_source = 'EXPLICIT_STOP' if signal.stop is not None else 'DECISION_INVALIDATION' if stop is not None else None
    if stop is None:
        protected=s.protected_low if side>0 else s.protected_high
        if protected and protected.confirmed and protected.confirmation_timestamp <= frame.candle.timestamp:
            stop=protected.price;stop_source=('PROTECTED_LOW:' if side>0 else 'PROTECTED_HIGH:')+protected.id
    values.update(stop_price=stop, invalidation_source=stop_source)
    entries = (exact,) if exact is not None else zone or ()
    if any(not isfinite(v) or v<=0 for v in (*entries, *((stop,) if stop is not None else ()))) or (zone and zone[0]>zone[1]):
        return ShadowTradePlan(**{**values,'geometry_quality':'INVALID'}, reasons=('INVALID_PRICE_OR_ZONE',))
    if not entries:
        return ShadowTradePlan(**values,reasons=('NO_ENTRY_GEOMETRY',))
    # Conservative zone edge: every admissible zone fill must pass the same RR rule.
    entry=max(entries) if side>0 else min(entries)
    levels=opposing_levels(market,side)
    levels += [(l.price,'LIQUIDITY_LEVEL:'+l.id) for l in s.liquidity_levels
        if l.known_since <= frame.candle.timestamp and l.side == ('HIGH' if side>0 else 'LOW')]
    if signal.opposing_level is not None:levels.append((signal.opposing_level,'ENTRY_ENGINE_TARGET'))
    nearest=nearest_opposing([(v,src) for v,src in levels if isfinite(v) and v>0],entry,side)
    if signal.take_profit_levels:
        target, target_source=signal.take_profit_levels[0], 'EXPLICIT_TP1'
    else:
        target,target_source=nearest if nearest else (None,None)
    values.update(tp1=target,tp1_source=target_source)
    if stop is not None and any((e-stop)*side<=0 for e in entries):
        return ShadowTradePlan(**{**values,'geometry_quality':'INVALID'},reasons=('STOP_WRONG_SIDE',))
    if target is not None and (target<=0 or not isfinite(target) or any((target-e)*side<=0 for e in entries)):
        return ShadowTradePlan(**{**values,'geometry_quality':'INVALID'},reasons=('TARGET_WRONG_SIDE',))
    if stop is None or target is None:
        return ShadowTradePlan(**values,reasons=tuple(x for x,missing in [('NO_STRUCTURAL_STOP',stop is None),('NO_OPPOSING_TARGET',target is None)] if missing))
    risk,reward,rr=directional_geometry(entry,stop,target,side)
    return ShadowTradePlan(**{**values,'geometry_quality':'VALID' if rr>=config.min_rr else 'INVALID'},
        risk_per_unit=risk,reward_to_tp1=reward,rr_tp1=rr,
        reasons=() if rr>=config.min_rr else ('POOR_RR_GEOMETRY',))


class ShadowPlanner:
    def __init__(self, recorder):
        self.recorder=recorder
        self.failed=False
        try:
            with recorder.connect() as db:
                db.execute('CREATE TABLE IF NOT EXISTS shadow_trade_plans (signal_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, geometry_quality TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL)')
                db.commit()
        except Exception:
            self.failed=True

    def observe(self, signal, decision, frame, config):
        if not self.recorder.config.enabled:return None
        try:
            plan=build_plan(signal,decision,frame,config)
            if plan is None:return None
            with self.recorder.connect() as db:
                db.execute('INSERT OR IGNORE INTO shadow_trade_plans VALUES(?,?,?,?,?)',
                    (plan.signal_id,plan.symbol,plan.geometry_quality,plan.created_at.isoformat(),plan.model_dump_json()))
                db.commit()
                row=db.execute('SELECT payload FROM shadow_trade_plans WHERE signal_id=?',(signal.id,)).fetchone()
            self.failed=False
            return ShadowTradePlan.model_validate_json(row[0])
        except Exception:
            self.failed=True
            return None

    def plans(self, symbol=None, geometry_quality=None, limit=50):
        query='SELECT payload FROM shadow_trade_plans WHERE 1=1';args=[]
        for key,value in [('symbol',symbol.upper() if symbol else None),('geometry_quality',geometry_quality)]:
            if value is not None:query+=' AND '+key+'=?';args.append(value)
        with self.recorder.connect() as db:
            return [ShadowTradePlan.model_validate_json(row[0]) for row in db.execute(
                query+' ORDER BY created_at DESC,signal_id LIMIT ?',(*args,max(1,min(limit,200))))]

    def status(self):
        try:
            with self.recorder.connect() as db:count=db.execute('SELECT COUNT(*) FROM shadow_trade_plans').fetchone()[0]
            return {'planner_status':'ERROR' if self.failed else 'ACTIVE' if self.recorder.config.enabled else 'DISABLED','plans_count':count}
        except Exception:
            return {'planner_status':'ERROR','plans_count':None}
