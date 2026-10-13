def detect(ctx):
    v=ctx.frame.indicators.volume
    if v.relative_volume is None or v.volume_zscore is None:return []
    if v.relative_volume<ctx.config.rvol_expansion or v.volume_zscore<ctx.config.volume_zscore:return []
    return [ctx.result('VOLUME_EXPANSION',ctx.body_direction,'CONFIRMED',ctx.candle.timestamp.isoformat(),support=[f'RVOL {v.relative_volume:.2f}; volume Z {v.volume_zscore:.2f} (one VOLUME group)'],waiting=['A structural setup; volume alone is not an opportunity'])]
