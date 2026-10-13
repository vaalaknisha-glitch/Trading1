from .models import BehaviorResult

def evaluate(session,profile,revenge,overtrading,fomo):
    evidence=list(revenge.evidence)+list(overtrading.evidence)
    score=min(35,session.consecutive_losses*15)+revenge.score*.3+overtrading.score*.25+fomo.score*.1
    if session.daily_loss_pct is not None and session.daily_loss_pct>=profile.max_daily_loss_pct*.75:score+=20;evidence.append('DAILY_LOSS_NEAR_LIMIT')
    if session.cooldown_until:score+=20;evidence.append('COOLDOWN_ACTIVE')
    score=round(min(100,score),1)
    return BehaviorResult(score=score,state='CRITICAL' if score>=80 else 'HIGH' if score>=60 else 'ELEVATED' if score>=30 else 'NORMAL',evidence=tuple(dict.fromkeys(evidence)))
