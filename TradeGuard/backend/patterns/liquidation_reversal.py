def detect(ctx):
    if not ctx.ready('liquidations'):return []
    out=[]
    for cluster in ctx.frame.derivatives.liquidations.clusters[-2:]:
        if cluster.end>ctx.frame.timestamp:continue
        d='BULLISH' if cluster.side=='LONG' else 'BEARISH'
        broken=any(e.direction==d and e.confirmation_timestamp>cluster.end for e in ctx.events('CHOCH','BOS'))
        reclaim=ctx.candle.close>cluster.upper if d=='BULLISH' else ctx.candle.close<cluster.lower
        out.append(ctx.result('LIQUIDATION_REVERSAL',d,'CONFIRMED' if broken and reclaim else 'DEVELOPING',cluster.end.isoformat(),level=cluster.lower if d=='BULLISH' else cluster.upper,levels=[cluster.lower,cluster.upper],support=[f'Statistical {cluster.classification}, {cluster.count} events'],waiting=[] if broken and reclaim else ['Later opposite structure break and cluster reclaim']))
    return out
