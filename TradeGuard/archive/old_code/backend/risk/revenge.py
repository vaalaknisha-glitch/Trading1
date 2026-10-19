from .models import BehaviorResult

def detect(trades,plan,sizing,now,config):
    closed=sorted((t for t in trades if not t.simulated and t.closed_at and t.closed_at<=now),key=lambda t:t.closed_at)
    losses=[t for t in closed if t.pnl<0 and (now-t.closed_at).total_seconds()<=config.revenge_window_minutes*60]
    evidence=[]
    if losses:evidence.append('RECENT_REALIZED_LOSS')
    if len(losses)>=2:evidence.append('MULTIPLE_RECENT_LOSSES')
    if losses and sizing and sizing.risk_amount>=losses[-1].risk_amount*config.revenge_size_increase:evidence.append('RISK_SIZE_INCREASE_AFTER_LOSS')
    if len([t for t in losses if t.symbol==plan.symbol and t.direction==plan.direction])>=2:evidence.append('REPEATED_SAME_DIRECTION_AFTER_LOSSES')
    invalidated=[t for t in closed if t.symbol==plan.symbol and t.exit_reason=='THESIS_INVALIDATED' and (now-t.closed_at).total_seconds()<=config.revenge_window_minutes*60]
    if len(invalidated)>=2:evidence.append('REPEATED_THESIS_AFTER_INVALIDATION')
    score=min(100,len(evidence)*20)
    return BehaviorResult(score=score,state='REVENGE_RISK_HIGH' if len(evidence)>=3 else 'ELEVATED' if len(evidence)>=2 else 'NORMAL',evidence=tuple(evidence))
