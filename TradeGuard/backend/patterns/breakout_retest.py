from .common import direction

def detect(ctx):
    out=[]
    for e in ctx.events('BOS','ZONE_BREAK')[-4:]:
        if e.level is None:continue
        later=ctx.candle.timestamp>=e.confirmation_timestamp
        held=ctx.holds(e.level,e.direction)
        retest=later and ctx.touches(e.level) and held and ctx.trend==e.direction
        state='INVALIDATED' if later and not held else 'CONFIRMED' if retest else 'CONFIRMING'
        out.append(ctx.result('BREAKOUT_RETEST',e.direction,state,e.id,level=e.level,levels=[e.level],
            support=[f'Confirmed structural close beyond {e.level}']+(['Later retest held with aligned structure'] if retest else []),
            against=['Close returned through invalidation'] if state=='INVALIDATED' else [],
            waiting=[] if retest or state=='INVALIDATED' else ['Retest and acceptance of broken level'],stage='RETEST' if retest else 'BREAKOUT'))
    return out
