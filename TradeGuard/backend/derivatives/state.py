def price_oi(price_change, oi_change):
    if price_change is None or oi_change is None: return 'UNDEFINED'
    if abs(price_change)<.0005 or abs(oi_change)<.05: return 'MIXED'
    return 'PRICE_'+('UP' if price_change>0 else 'DOWN')+'_OI_'+('UP' if oi_change>0 else 'DOWN')


def participation(oi):
    return {'RISING':'EXPANDING','EXTREME_INCREASE':'EXPANDING','FALLING':'CONTRACTING','EXTREME_DECREASE':'CONTRACTING','FLAT':'NORMAL'}.get(oi.state,'UNDEFINED')
