"""One bounded contribution per logical group, never one vote per indicator."""
from backend.patterns.models import Group,GroupEvidence
from backend.patterns.common import direction

def sign(d):return 1 if d=='BULLISH' else -1 if d=='BEARISH' else 0

def collect(frame,quality,config):
    ind=frame.indicators;m=frame.market;s=m.structure;f=frame.flow;d=frame.derivatives
    rows={g:GroupEvidence(group=g,reasons=('No usable observation',)) for g in Group}
    def put(group,value,*reasons):
        if value is not None:rows[Group(group)]=GroupEvidence(group=group,value=max(-1,min(1,value)),available=True,reasons=tuple(reasons))
    if 'candles' in quality.disabled or 'structure' in quality.disabled:return tuple(rows.values())
    structural=direction(s.structure_state)
    if s.structure_state!='UNDEFINED':put('STRUCTURE',sign(structural),f'Confirmed structure: {s.structure_state}')
    ema=[ind.trend.ema_20,ind.trend.ema_50,ind.trend.ema_200]
    if all(v is not None for v in ema):
        aligned=1 if ema[0]>ema[1]>ema[2] else -1 if ema[0]<ema[1]<ema[2] else 0
        put('TREND',aligned,'EMA20/50/200 alignment (one TREND contribution)')
    if ind.momentum.rsi is not None:put('MOMENTUM',(ind.momentum.rsi-50)/50,f'RSI {ind.momentum.rsi:.1f}; high RSI is not reversal confirmation')
    body=1 if frame.candle.close>frame.candle.open else -1 if frame.candle.close<frame.candle.open else 0
    if ind.volume.relative_volume is not None:put('VOLUME',body*min(1,ind.volume.relative_volume/config.rvol_expansion),f'Closed candle RVOL {ind.volume.relative_volume:.2f}')
    if 'order_flow' not in quality.disabled:
        delta=f.bucket.delta_percent/100
        cvd=1 if f.cvd_change_5m>0 else -1 if f.cvd_change_5m<0 else 0
        put('ORDER_FLOW',(delta+cvd)/2,'Continuous observed Delta/CVD combined once')
    if 'oi' not in quality.disabled:
        p={'PRICE_UP_OI_UP':1,'PRICE_DOWN_OI_UP':-1,'PRICE_UP_OI_DOWN':.25,'PRICE_DOWN_OI_DOWN':-.25,'MIXED':0}.get(d.price_oi_state)
        if p is not None:
            # Funding modifies this group's bounded result, never adds votes.
            if 'funding' not in quality.disabled and d.funding.state=='EXTREME_POSITIVE':p=min(p,.5)
            if 'funding' not in quality.disabled and d.funding.state=='EXTREME_NEGATIVE':p=max(p,-.5)
            put('DERIVATIVES',p,f'Aligned price/OI: {d.price_oi_state}; funding modifies only this group')
    if m.volatility_state!='UNDEFINED':put('VOLATILITY',0 if m.volatility_state in {'LOW','EXTREME'} else sign(structural)*.5,f'Volatility regime {m.volatility_state}')
    events=[e for e in s.recent_liquidity_events if e.confirmation_timestamp<=frame.timestamp]
    if events:
        latest=events[-1]
        put('LIQUIDITY',-.5 if latest.side=='HIGH' else .5 if latest.side=='LOW' else 0,'Confirmed liquidity event; not standalone direction confirmation')
    extension=m.price_position.ema20.atr
    if extension is not None:put('PRICE_LOCATION',sign(structural)*max(-1,1-abs(extension)/config.chase_atr),f'EMA20 distance {extension:.2f} ATR')
    if m.regime!='UNDEFINED':put('MARKET_REGIME',0 if m.regime in {'CLIMAX','PARABOLIC','BASE','TRANSITION'} else sign(structural)*.5,f'Observed regime {m.regime}')
    return tuple(rows.values())
