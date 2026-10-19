from backend.patterns.models import HardGateResult

def hard_gates(frame,quality,entry,geometry,config):
    out=[]
    def add(code,effect,reason):out.append(HardGateResult(code=code,effect=effect,reason=reason))
    if quality.state=='UNUSABLE':add('DATA_UNUSABLE','NO_ENTRY','Core candle evidence is unusable')
    if 'candles' in quality.disabled:add('INSUFFICIENT_HISTORY','NO_ENTRY',quality.disabled['candles'])
    if 'structure' in quality.disabled:add('PROVISIONAL_STRUCTURE','WAIT','Structure must be confirmed')
    if frame.flow and frame.flow.data_continuity=='GAPPED':add('CVD_GAPPED','WAIT','CVD confirmation is disabled after known observation gaps')
    if 'orderbook' in quality.disabled:add('ORDERBOOK_UNAVAILABLE','NO_ENTRY','Complete live book window is unavailable; entry geometry cannot be validated')
    ext=geometry.get('extension_atr')
    if ext is not None and ext>=config.extreme_atr:add('EXTREME_EXTENSION','WAIT','Price is too extended for a fresh entry')
    if frame.market.regime=='PARABOLIC':add('PARABOLIC_MARKET','WAIT','Parabolic expansion blocks a fresh entry')
    if frame.market.regime in {'CLIMAX','POST_CLIMAX'}:add('CLIMAX_ACTIVE','WAIT','Climax context blocks a fresh entry')
    if frame.market.volatility_state=='EXTREME':add('VOLATILITY_SHOCK','WAIT','Extreme volatility')
    rr=geometry.get('reward_risk')
    if rr is not None and rr<config.min_rr:add('POOR_RR_GEOMETRY','SKIP','Nearest known opposing level gives insufficient reward/risk geometry')
    return tuple(out)
