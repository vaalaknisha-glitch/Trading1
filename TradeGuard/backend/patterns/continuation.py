def detect(ctx):
    d=ctx.trend
    if d=='NEUTRAL':return []
    frames=ctx.history[-ctx.config.pattern_window:]+[ctx.frame]
    impulse=next((f for f in frames if (f.market.regime=='IMPULSE' or f.indicators.volatility.atr and abs(f.candle.close-f.candle.open)>=ctx.config.impulse_atr*f.indicators.volatility.atr) and (f.candle.close>f.candle.open)==(d=='BULLISH')),None)
    if not impulse:return []
    after=[f for f in frames if f.timestamp>impulse.timestamp]
    pullback=next((f for f in after if f.market.regime=='PULLBACK' or (f.candle.close<f.candle.open)==(d=='BULLISH')),None)
    swing=ctx.structure.last_hl if d=='BULLISH' else ctx.structure.last_lh
    hl=bool(pullback and swing and swing.confirmation_timestamp>pullback.timestamp and swing.confirmation_timestamp<=ctx.frame.timestamp)
    breakout=next((e for e in ctx.events('BOS') if hl and e.direction==d and e.confirmation_timestamp>swing.confirmation_timestamp),None)
    reacceleration=next((f for f in after if hl and f.timestamp>swing.confirmation_timestamp and (f.candle.close>pullback.candle.high if d=='BULLISH' else f.candle.close<pullback.candle.low)),None)
    # A subsequent directional BOS itself proves reacceleration past a known swing.
    stage='CONTINUATION_CONFIRMED' if breakout else 'CONTINUATION_WATCH' if reacceleration and reacceleration.timestamp<ctx.frame.timestamp else 'REACCELERATION' if reacceleration else 'HL' if hl and d=='BULLISH' else 'LH' if hl else 'PULLBACK' if pullback else 'IMPULSE'
    return [ctx.result('TREND_CONTINUATION',d,'CONFIRMED' if breakout else 'CONFIRMING' if hl else 'DEVELOPING',impulse.timestamp.isoformat(),
        level=swing.price if hl else impulse.candle.low if d=='BULLISH' else impulse.candle.high,stage=stage,
        support=['Observed directional impulse']+(['Subsequent pullback'] if pullback else [])+(['Confirmed HL/LH after pullback'] if hl else [])+(['Directional reacceleration'] if reacceleration or breakout else [])+(['Later continuation BOS'] if breakout else []),
        waiting=[] if breakout else ['Pullback, confirmed HL/LH, then later continuation BOS'])]
