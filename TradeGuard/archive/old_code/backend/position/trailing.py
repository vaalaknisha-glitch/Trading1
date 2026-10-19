def reference(position,frame,mode,config,manual=None):
    if frame is None or position.current_price is None:return None
    side=1 if position.direction=='LONG' else -1
    if mode=='MANUAL':level=manual
    elif mode=='ATR':level=position.current_price-side*config.trailing_atr*frame.indicators.volatility.atr if frame.indicators.volatility.atr else None
    elif mode=='EMA':level=frame.indicators.trend.ema_20
    elif mode=='VWAP':level=frame.indicators.volume.vwap
    else:
        swing=frame.market.structure.last_hl if side==1 else frame.market.structure.last_lh
        level=swing.price if swing and swing.confirmation_timestamp<=frame.timestamp else None
    if level is None or level<=0 or (position.current_price-level)*side<=0 or (position.stop_price is not None and (level-position.stop_price)*side<0):return None
    return level
