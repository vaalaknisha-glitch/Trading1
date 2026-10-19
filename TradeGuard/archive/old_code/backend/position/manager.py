"""Pure observed-price accounting. Excursions do not include unobserved history."""
from math import isfinite

def observe(position,price,timestamp,*,high=None,low=None):
    if not isfinite(price) or price<=0:raise ValueError('Invalid price')
    if timestamp<position.opened_at or position.last_update and timestamp<position.last_update:raise ValueError('Position observations must be chronological')
    if position.state=='CLOSED':return position
    high=price if high is None else high;low=price if low is None else low
    if not all(isfinite(v) and v>0 for v in [high,low]) or not low<=price<=high:raise ValueError('Invalid observation range')
    highest=max(position.highest_price_since_entry,high);lowest=min(position.lowest_price_since_entry,low)
    side=1 if position.direction=='LONG' else -1
    favorable=max(0,(highest-position.entry_price) if side==1 else position.entry_price-lowest)
    adverse=max(0,(position.entry_price-lowest) if side==1 else highest-position.entry_price)
    distance=abs(position.entry_price-position.initial_stop)
    unrealized=(price-position.entry_price)*side*position.quantity/position.initial_risk_R
    gap=position.observation_gap or bool(position.last_update and (timestamp-position.last_update).total_seconds()>30)
    return position.model_copy(update={'current_price':price,'current_R':position.realized_R+unrealized,'unrealized_R':unrealized,'highest_price_since_entry':highest,'lowest_price_since_entry':lowest,'mfe_absolute':favorable,'mae_absolute':adverse,'mfe_percent':favorable/position.entry_price*100,'mae_percent':adverse/position.entry_price*100,'MFE':favorable/distance,'MAE':adverse/distance,'last_update':timestamp,'observation_gap':gap})

def realize(position,price,fraction,timestamp):
    if position.state!='ACTIVE' or not 0<fraction<=1:raise ValueError('Active position and valid fraction required')
    p=observe(position,price,timestamp);qty=p.quantity*fraction;side=1 if p.direction=='LONG' else -1
    pnl=(price-p.entry_price)*side*qty
    remaining=max(0,p.quantity-qty);realized=p.realized_pnl+pnl;rr=realized/p.initial_risk_R
    p=p.model_copy(update={'quantity':remaining,'realized_pnl':realized,'realized_R':rr,'state':'CLOSED' if fraction==1 else 'ACTIVE','closed_at':timestamp if fraction==1 else None,'version':p.version+1})
    unrealized=(price-p.entry_price)*side*remaining/p.initial_risk_R
    return p.model_copy(update={'unrealized_R':unrealized,'current_R':rr+unrealized}),pnl,qty
