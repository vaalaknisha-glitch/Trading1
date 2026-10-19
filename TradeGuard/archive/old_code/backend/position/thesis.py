from datetime import timedelta


def evaluate(position,plan,frame):
    if frame is None or not frame.candle.confirmed or frame.market.structure.status!='CONFIRMED' or not frame.history_contiguous:return 'UNAVAILABLE',False,False,False
    side=1 if position.direction=='LONG' else -1
    level=plan.invalidation_level or plan.stop_loss
    closed_after_entry=frame.candle.timestamp+timedelta(minutes=int(frame.candle.interval))>position.opened_at
    invalid=level is not None and (frame.candle.close-level)*side<0 and closed_after_entry
    opposite='BEARISH' if side==1 else 'BULLISH'
    events=[e for e in frame.market.structure.recent_events if e.confirmed and position.opened_at<e.confirmation_timestamp<=frame.timestamp and e.direction==opposite]
    choch=next((e for e in reversed(events) if e.type=='CHOCH'),None)
    bos=next((e for e in events if e.type=='BOS' and (not choch or e.confirmation_timestamp>choch.confirmation_timestamp)),None)
    protected=frame.market.structure.protected_low if side==1 else frame.market.structure.protected_high
    # Preserve the original protected reference when Phase 3 switches trend and clears it.
    original=plan.market_snapshot.get('position_reference',{}).get('protected_level')
    boundary=original if original is not None else protected.price if protected and protected.confirmation_timestamp<=frame.timestamp else None
    lost=closed_after_entry and boundary is not None and (frame.candle.close-boundary)*side<0
    state='THESIS_INVALIDATED' if invalid else 'THESIS_WEAKENING' if choch or bos or lost else 'THESIS_VALID'
    return state,bool(choch),bool(bos),bool(lost)
