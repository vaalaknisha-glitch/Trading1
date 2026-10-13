def detect(ctx):
    compressed=any(f.market.regime=='COMPRESSION' for f in ctx.history[-ctx.config.pattern_window:])
    if not compressed:return []
    out=[]
    for e in ctx.events('RANGE_BREAK','BOS'):
        if e.confirmation_timestamp!=ctx.frame.timestamp:continue
        if ctx.frame.market.volatility_state not in {'HIGH','EXTREME'}:continue
        out.append(ctx.result('VOLATILITY_COMPRESSION_BREAKOUT',e.direction,'CONFIRMED',e.id,level=e.level,levels=[e.level],support=['Previously observed compression',f'{e.type} and volatility expansion']))
    return out
