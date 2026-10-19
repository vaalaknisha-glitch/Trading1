"""Closed-bar management, next-open entry; original V1 evaluator untouched."""
from datetime import timedelta
from math import isfinite
from backend.market.models import utc_datetime
from ..evaluator import Evaluator
from ..models import StrategyDefinition, MINUTES
from ..series import SeriesCache
from .models import parse_strategy
from .providers import Evidence
from .state import Position


def open_position(strategy, evidence, signal_at, at, price):
    s, p = strategy.initial_stop_policy, strategy.profit_policy
    side = 1 if strategy.direction == 'LONG' else -1
    atr = evidence.atr(strategy.signal_timeframe, signal_at)
    structure = evidence.levels.latest(strategy.direction, signal_at)
    if s.kind == 'FIXED_PERCENT':
        risk = price*s.percent/100
    elif s.kind == 'ATR_MULTIPLE':
        if atr is None: raise ValueError('ATR unavailable')
        risk = atr*s.atr_multiple
    else:
        if structure is None or side*(price-structure) <= 0:
            raise ValueError('Confirmed structural stop unavailable or wrong side')
        risk = side*(price-structure)
        if s.kind in ('STRUCTURE_ATR_BUFFER', 'HYBRID_MAX_DISTANCE'):
            if atr is None: raise ValueError('ATR unavailable')
            risk = risk+atr*s.atr_buffer if s.kind == 'STRUCTURE_ATR_BUFFER' else max(risk, atr*s.atr_multiple)
    if not isfinite(risk) or risk <= 0 or price-side*risk <= 0:
        raise ValueError('Invalid initial risk/stop')
    target = None
    if p.kind == 'STRUCTURE_TARGET':
        target = evidence.levels.opposing(strategy.direction, price, signal_at)
        if target is None: raise ValueError('Confirmed opposing level unavailable')
    elif p.kind != 'NO_HARD_TARGET':
        if p.kind == 'ATR_MULTIPLE_TARGET' and atr is None: raise ValueError('ATR target unavailable')
        distance = (price*p.value/100 if p.kind == 'FIXED_PERCENT_TARGET' else
                    risk*p.value if p.kind == 'R_MULTIPLE_TARGET' else atr*p.value)
        target = price+side*distance
    if target is not None and (target <= 0 or side*(target-price) <= 0):
        raise ValueError('Invalid target')
    partials = []
    for rule in strategy.management_policy.partials:
        if rule.trigger == 'ATR_MULTIPLE' and atr is None: raise ValueError('Partial ATR unavailable')
        distance = risk*rule.value if rule.trigger == 'R_MULTIPLE' else price*rule.value/100 if rule.trigger == 'FIXED_PERCENT' else atr*rule.value
        trigger = price+side*distance
        if trigger <= 0 or distance <= 0: raise ValueError('Invalid partial price')
        partials.append(trigger)
    if any(side*(b-a) <= 0 for a,b in zip(partials, partials[1:])):
        raise ValueError('Partial rules must have strictly increasing favorable distances')
    pos = Position(signal_at.isoformat(), strategy.direction, status='OPEN', initial_entry=price,
        initial_stop=price-side*risk, initial_risk=risk, initial_risk_percent=100*risk/price,
        initial_risk_atr_ratio=risk/atr if atr else None, entry_at=at.isoformat(), entry_atr=atr,
        remaining_quantity=1, current_stop=price-side*risk, hard_target=target,
        break_even_armed=strategy.management_policy.break_even.enabled,
        trailing_armed=strategy.management_policy.trailing.enabled, partial_prices=partials,
        max_favorable_price=price, max_adverse_price=price)
    pos.charge_entry(strategy.execution_policy, at)
    return pos


def process_bar(pos, c, at_close, strategy, evidence):
    """Stops/targets present at open govern this bar. Management commits at close."""
    side, management, costs = pos.side, strategy.management_policy, strategy.execution_policy
    old_stop = pos.current_stop
    stop_hit = c.low <= old_stop if side == 1 else c.high >= old_stop
    favorable = c.high if side == 1 else c.low
    target_hit = pos.hard_target is not None and side*(favorable-pos.hard_target) >= 0
    partial_hit = any(i not in pos.partial_rules_triggered and side*(favorable-price) >= 0 for i,price in enumerate(pos.partial_prices))
    # A time stop scheduled at the prior close is market-at-next-open.
    if pos.time_exit_pending:
        pos.fill(pos.remaining_quantity, c.open, c.timestamp, 'TIME_EXIT', 'TIME_STOP', costs)
        return
    pos.bars_held += 1
    if stop_hit:
        favorable_r = side*(favorable-pos.initial_entry)/pos.initial_risk
        activation_hit = (management.break_even.enabled and not pos.break_even_active and favorable_r >= management.break_even.activation_r
                          or management.trailing.enabled and not pos.trailing_active and favorable_r >= management.trailing.activation_r)
        reason = 'STOP_AMBIGUOUS' if target_hit or partial_hit or activation_hit else 'STOP'
        if reason == 'STOP_AMBIGUOUS':
            pos.event(at_close, 'AMBIGUOUS_EVENT', old_stop, 'ACTIVE_STOP_AND_FAVORABLE_EXIT_OR_ACTIVATION_TOUCHED')
        fill = min(c.open, old_stop) if side == 1 else max(c.open, old_stop)
        pos.fill(pos.remaining_quantity, fill, at_close, 'STOP_EXIT', reason, costs)
        return
    # Thresholds were fixed at entry. Execute in favorable-price order, capped
    # at hard target; no assumed intrabar management state or improved gap fill.
    for i, price in enumerate(pos.partial_prices):
        if i in pos.partial_rules_triggered or side*(favorable-price) < 0:
            continue
        if pos.hard_target is not None and side*(price-pos.hard_target) > 0:
            continue
        pos.partial_rules_triggered.append(i)
        pos.fill(management.partials[i].close_fraction, price, at_close, 'PARTIAL_EXIT', f'RULE_{i}', costs)
        if pos.status == 'CLOSED': return
    if target_hit:
        pos.fill(pos.remaining_quantity, pos.hard_target, at_close, 'TARGET_EXIT', 'HARD_TARGET', costs)
        return
    # Fully surviving bar: extrema are known and occurred while some qty open.
    pos.observe(c.open, c.high, c.low, c.close)
    be = management.break_even
    if be.enabled and not pos.break_even_active and pos.mfe_R >= be.activation_r:
        pos.break_even_active = True; pos.break_even_armed = False
        pos.event(at_close, 'BREAK_EVEN_ACTIVATED', c.close, 'CLOSED_BAR_ACTIVATION')
        offset = pos.initial_entry*(be.offset_bps or 0)/10000 if be.offset_bps is not None else pos.initial_risk*(be.offset_r or 0)
        pos.tighten(pos.initial_entry+side*offset, at_close, 'BREAK_EVEN_NEXT_BAR')
    trail = management.trailing
    if trail.enabled and (pos.trailing_active or pos.mfe_R >= trail.activation_r):
        if not pos.trailing_active:
            pos.trailing_active = True; pos.trailing_armed = False
            pos.event(at_close, 'TRAILING_ACTIVATED', c.close, 'CLOSED_BAR_ACTIVATION')
        atr = evidence.atr(strategy.execution_timeframe, at_close)
        candidate = None
        if trail.kind == 'ATR' and atr is not None:
            candidate = c.close-side*atr*trail.atr_multiple
        elif trail.kind == 'STRUCTURE':
            level = evidence.levels.latest(pos.direction, at_close)
            if level is not None and (not trail.atr_buffer or atr is not None):
                candidate = level-side*(atr or 0)*trail.atr_buffer
        elif trail.kind == 'EMA':
            ema = evidence.ema(strategy.execution_timeframe, trail.ema_period, at_close)
            if ema is not None and (not trail.atr_buffer or atr is not None):
                candidate = ema-side*(atr or 0)*trail.atr_buffer
        pos.tighten(candidate, at_close, trail.kind+'_TRAIL_NEXT_BAR')
    if pos.current_stop != old_stop and (c.low <= pos.current_stop if side == 1 else c.high >= pos.current_stop):
        pos.event(at_close, 'AMBIGUOUS_EVENT', pos.current_stop,
                  'NEW_STOP_TOUCHED_WITHIN_ACTIVATION_BAR; NO_RETROACTIVE_FILL; EFFECTIVE_NEXT_OPEN')
    maximum = management.max_bars
    if maximum is not None:
        required = maximum if management.time_stop_basis == 'EXECUTION' else maximum*MINUTES[strategy.signal_timeframe]/MINUTES[strategy.execution_timeframe]
        if pos.bars_held >= required:
            pos.time_exit_pending = True


class DynamicEvaluator:
    def __init__(self, candles, *, levels=None):
        self.candles = candles
        self.cache = SeriesCache(candles)
        self.evidence = Evidence(self.cache, levels)

    def evaluate(self, strategy, start, end):
        if isinstance(strategy, (dict, str)):
            strategy = parse_strategy(strategy)
        if isinstance(strategy, StrategyDefinition):
            return Evaluator(self.candles).evaluate(strategy, start, end)
        if strategy.management_policy.opposite_signal_exit:
            raise NotImplementedError('OPPOSITE_SIGNAL_EXIT has no supplied invalidation signal provider')
        start, end = utc_datetime(start), utc_datetime(end)
        if start >= end: raise ValueError('Invalid range')
        bars = self.cache.bars[strategy.execution_timeframe]
        step = timedelta(minutes=MINUTES[strategy.execution_timeframe])
        if not bars or bars[0].timestamp > start or bars[-1].timestamp+step < end:
            raise ValueError('Execution data does not cover range')
        signal_times = set(self.cache.closes[strategy.signal_timeframe])
        position, pending = None, None
        closed, invalid, signals = [], [], []
        for c in bars:
            at_close = c.timestamp+step
            if c.timestamp < start or at_close > end: continue
            # A signal at the boundary is available before this execution open.
            # Do not re-enter from an already-consumed signal.
            if position is None and c.timestamp in signal_times and c.timestamp > start:
                if all(self.cache.matches(rule, c.timestamp) for rule in strategy.entry_conditions):
                    pending = Position(c.timestamp.isoformat(), strategy.direction)
                    signals.append(pending.signal_at)
            if pending is not None and position is None:
                try:
                    position = open_position(strategy, self.evidence, utc_datetime(pending.signal_at), c.timestamp, c.open)
                except ValueError as exc:
                    invalid.append(dict(signal_at=pending.signal_at, reason=str(exc), status='INVALID_NO_ENTRY'))
                pending = None
            if position is not None:
                process_bar(position, c, at_close, strategy, self.evidence)
                if position.status == 'CLOSED':
                    closed.append(position.record()); position = None
        if position is None and end in signal_times and all(self.cache.matches(rule, end) for rule in strategy.entry_conditions):
            pending = Position(end.isoformat(), strategy.direction)
            signals.append(pending.signal_at)
        return dict(schema_version='STRATEGY_LAB_V2', strategy=strategy.model_dump(mode='json'),
            start=start.isoformat(), end=end.isoformat(), signals=signals, closed_trades=closed,
            open_position=position.record() if position else None, pending_entry=pending.record() if pending else None, invalid_entries=invalid,
            metrics=dict(trades=len(closed), gross_total_R=sum(p['realized_gross_R'] for p in closed),
                         net_total_R=sum(p['realized_net_R'] for p in closed)),
            excursion_quality='LOWER_BOUND_ON_EXIT_BAR', management_timing='CLOSE_COMMIT_NEXT_OPEN')
