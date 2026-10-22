"""PAPER exit actions. Changes apply after existing barriers, never retroactively."""
import math

ACTIONS=('KEEP','PROTECT','EXTEND','RIDE','CLOSE')

def apply_action(p,action,price,atr):
    if action not in ACTIONS or action in ('KEEP','CLOSE'):return
    if not all(math.isfinite(v) and v>0 for v in (price,atr)):return
    d=p.get('d',1 if p['side']=='LONG' else -1)
    # No action can widen the existing stop or cancel the original loss protection.
    multiple={'PROTECT':1.,'EXTEND':2.,'RIDE':3.}[action]
    candidate=price-d*multiple*atr
    p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
    p['dynamic_trail_atr']=multiple
    if action=='RIDE':p['target']=None
    elif action=='EXTEND':
        target=price+d*4*atr
        old=p.get('target')
        p['target']=target if old is None else (max(old,target) if d==1 else min(old,target))
    p['exit_action']=action

def trail(p,price,atr):
    d=p.get('d',1 if p['side']=='LONG' else -1)
    p['best']=max(p['best'],price) if d==1 else min(p['best'],price)
    if p.get('dynamic_trail_atr') is not None:
        candidate=p['best']-d*p['dynamic_trail_atr']*atr
        # A shrinking ATR may put the proposed stop beyond the current price.
        # Close at the next observed quote, never pretend an earlier fill occurred.
        p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)

def target_hit(p,price):
    d=p.get('d',1 if p['side']=='LONG' else -1)
    return p.get('target') is not None and d*(price-p['target'])>=0

def protect_profit(p,price,atr,risk,trail_atr,fee):
    """From +1R: without an AI trail, trail trail_atr behind the best price; with an AI trail, never below breakeven."""
    d=p.get('d',1 if p['side']=='LONG' else -1)
    if d*(price-p['entry'])<risk:return
    # Breakeven covers both fees; the AI trail may only be tighter than it.
    candidate=p['best']-d*trail_atr*atr if p.get('dynamic_trail_atr') is None else p['entry']*(1+d*2*fee)
    p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
