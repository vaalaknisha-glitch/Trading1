def detect(ctx):
    if not ctx.ready('order_flow'):return []
    d=ctx.frame.flow.latest_cvd_divergence
    if not d or not d.confirmed or d.timestamp>ctx.frame.timestamp:return []
    return [ctx.result('CVD_DIVERGENCE',d.direction,'CONFIRMED',d.timestamp.isoformat(),support=['Confirmed price pivots diverge from continuous observed CVD'],levels=d.price_pivots,waiting=['Price structure confirmation before treating divergence as reversal'])]
