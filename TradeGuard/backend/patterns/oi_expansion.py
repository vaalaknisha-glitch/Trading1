def detect(ctx):
    if not ctx.ready('oi'):return []
    d=ctx.frame.derivatives
    if d.oi_timestamp is None or d.oi.change_percent is None or d.oi.change_percent<=ctx.config.oi_change_percent:return []
    side='BULLISH' if d.price_oi_state=='PRICE_UP_OI_UP' else 'BEARISH' if d.price_oi_state=='PRICE_DOWN_OI_UP' else 'NEUTRAL'
    return [ctx.result('OI_EXPANSION',side,'CONFIRMED',d.oi_timestamp.isoformat(),support=[f'OI increased {d.oi.change_percent:.3f}%; aligned price/OI: {d.price_oi_state}'],waiting=['Structural setup; OI does not identify future direction'])]
