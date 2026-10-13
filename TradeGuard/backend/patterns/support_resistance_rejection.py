def detect(ctx):
    # Only zones that existed before this candle may be tested as a rejection.
    if not ctx.history:return []
    previous=ctx.history[-1].market.structure
    out=[]
    for d,zones in [('BULLISH',previous.support_zones),('BEARISH',previous.resistance_zones)]:
        for z in zones:
            ref=z.upper_bound if d=='BULLISH' else z.lower_bound
            if ctx.touches(z.center) and ctx.holds(ref,d) and ctx.body_direction==d:
                out.append(ctx.result('SUPPORT_RESISTANCE_REJECTION',d,'CONFIRMED',z.id+':'+ctx.candle.timestamp.isoformat(),level=z.lower_bound if d=='BULLISH' else z.upper_bound,levels=[z.lower_bound,z.upper_bound],support=[f'Previously confirmed zone rejected; {z.touches} pivot touches']))
    return out[-2:]
