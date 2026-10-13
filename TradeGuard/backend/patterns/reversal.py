from .common import direction,opposite

def progression(ctx):
    earlier=next((direction(f.market.structure_state) for f in reversed(ctx.history) if direction(f.market.structure_state)!='NEUTRAL'),ctx.trend)
    target=opposite(earlier)
    recent_choch=ctx.events('CHOCH')
    if recent_choch:target=recent_choch[-1].direction
    extension=ctx.frame.market.price_position.ema20.atr
    stretched=extension is not None and abs(extension)>=ctx.config.extended_atr
    z=ctx.frame.indicators.volume.volume_zscore
    climax=ctx.frame.market.regime in {'CLIMAX','PARABOLIC','POST_CLIMAX'}
    divergence=ctx.frame.flow.latest_cvd_divergence if ctx.ready('order_flow') else None
    if divergence and divergence.timestamp>ctx.frame.timestamp:divergence=None
    if target=='NEUTRAL' and extension is not None:target='BEARISH' if extension>0 else 'BULLISH'
    choch=next((e for e in reversed(ctx.events('CHOCH')) if e.direction==target),None)
    bos=next((e for e in ctx.events('BOS') if choch and e.direction==target and e.confirmation_timestamp>choch.confirmation_timestamp),None)
    # Retests are remembered from observed closed bars, not lost on the next bar.
    after=[f for f in ctx.history+[ctx.frame] if bos and f.candle.timestamp>=bos.confirmation_timestamp and f.timestamp<=ctx.frame.timestamp]
    touched=[f for f in after if f.indicators.volatility.atr and f.candle.low-ctx.config.retest_atr*f.indicators.volatility.atr<=bos.level<=f.candle.high+ctx.config.retest_atr*f.indicators.volatility.atr]
    retest=bool(touched and any((f.candle.close>bos.level if target=='BULLISH' else f.candle.close<bos.level) for f in touched) and ctx.holds(bos.level,target))
    weakening=ctx.trend=='NEUTRAL' and earlier!='NEUTRAL'
    watch=min(100,(40 if stretched else 0)+(20 if climax or z is not None and z>=ctx.config.volume_zscore else 0)+(20 if divergence and divergence.direction==target else 0)+(20 if weakening else 0))
    confirmation=(35 if choch else 0)+(35 if bos else 0)+(30 if retest else 0)
    stage='REVERSAL_CONFIRMED' if retest else 'RETEST' if touched else 'BOS' if bos else 'CHOCH' if choch else 'STRUCTURE_WEAKENING' if weakening else 'REVERSAL_WATCH' if watch>=60 else 'EXTENDED' if stretched else 'TREND_HEALTHY'
    return target,watch,confirmation,stage,choch,bos

def detect(ctx):
    target,watch,confirmation,stage,choch,bos=progression(ctx)
    if stage=='TREND_HEALTHY' or target=='NEUTRAL':return []
    source=choch.id if choch else ctx.history[-1].timestamp.isoformat() if ctx.history else ctx.frame.timestamp.isoformat()
    return [ctx.result('REVERSAL_WATCH',target,'CONFIRMED' if stage=='REVERSAL_CONFIRMED' else 'CONFIRMING' if choch else 'DEVELOPING',source,
        level=bos.level if bos else None,stage=stage,
        support=[f'Reversal progression: {stage}; watch {watch}, structure confirmation {confirmation}'],
        against=['Extension is not a confirmed reversal'] if not choch else [],
        waiting=[] if stage=='REVERSAL_CONFIRMED' else ['Opposite CHOCH, later BOS, then a held retest'])]
