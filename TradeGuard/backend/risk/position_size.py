from math import isfinite
from .models import Sizing

def calculate(equity,entry,stop,risk_pct,target,direction):
    if any(not isfinite(float(v)) or v<=0 for v in [equity,entry,stop,risk_pct,target]):raise ValueError('Positive finite equity, prices and risk percentage required')
    if risk_pct>100:raise ValueError('Risk percentage exceeds equity')
    side=1 if direction=='LONG' else -1 if direction=='SHORT' else 0
    distance=(entry-stop)*side;reward=(target-entry)*side
    if distance<=0:raise ValueError('INVALID_STOP: stop must be below LONG entry or above SHORT entry')
    if reward<=0:raise ValueError('INVALID_TARGET: target must lie in profit direction')
    risk=equity*risk_pct/100;quantity=risk/distance
    return Sizing(risk_amount=risk,risk_pct=risk_pct,stop_distance=distance,stop_distance_percent=distance/entry*100,position_notional=quantity*entry,quantity=quantity,planned_rr=reward/distance)
