from .common import direction
def detect(ctx):
    mtf=ctx.frame.mtf;macro=mtf.frames.get(ctx.config.macro_interval);primary=mtf.frames.get(ctx.config.primary_interval)
    if not macro or not primary or macro.direction!=primary.direction or macro.direction=='NEUTRAL':return []
    d=primary.direction;ind=ctx.frame.indicators
    refs=[ind.trend.ema_20,ind.volume.vwap]+[z.center for z in (ctx.structure.support_zones if d=='BULLISH' else ctx.structure.resistance_zones)]
    touched=next((v for v in refs if v is not None and ctx.touches(v)),None)
    if touched is None:return []
    entry=mtf.entry_timeframe_state
    confirmed=entry==d and ctx.body_direction==d and ctx.holds(touched,d)
    return [ctx.result('TREND_PULLBACK',d,'CONFIRMED' if confirmed else 'DEVELOPING',ctx.candle.timestamp.isoformat(),level=ctx.candle.low if d=='BULLISH' else ctx.candle.high,levels=[touched],
        support=[f'{ctx.config.macro_interval}m and {ctx.config.primary_interval}m structure aligned',f'Pullback touched reference {touched}'],
        waiting=[] if confirmed else [f'Entry timeframe {d} structure and rejection close'],stage='REACCELERATION' if confirmed else 'PULLBACK')]
