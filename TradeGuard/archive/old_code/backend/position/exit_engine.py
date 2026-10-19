from backend.patterns.quality import assess
from backend.patterns.config import Phase5Config
from .models import PositionDecisionSnapshot
from . import thesis,trailing,early_exit

def evaluate(position,plan,frame,config,now,*,full_exit=False,mode='STRUCTURE',manual=None):
    groups={k:None for k in config.exit_weights};hold=[];exit=[];warnings=[];levels=[]
    state,choch,bos,lost=thesis.evaluate(position,plan,frame)
    quality=assess(frame,Phase5Config()) if frame else None
    usable=bool(frame and quality.state!='UNUSABLE' and 'structure' not in quality.disabled and position.current_price is not None)
    if not usable:state='UNAVAILABLE';warnings.append('Confirmed market data or fresh price unavailable')
    if position.observation_gap:warnings.append('Observation gap: MFE/MAE cover observed prices only')
    structural=bool(choch or bos or lost)
    extended=False;near=False;shock=False
    if usable:
        side=1 if position.direction=='LONG' else -1
        groups['STRUCTURE']=1 if choch and bos and lost or state=='THESIS_INVALIDATED' else .7 if lost else .6 if bos else .45 if choch else 0
        (exit if structural or state=='THESIS_INVALIDATED' else hold).append('Confirmed opposing structure / protected level lost' if structural else 'Original price invalidation crossed' if state=='THESIS_INVALIDATED' else 'Confirmed structure and thesis remain intact')
        f=frame.flow;d=frame.derivatives
        if 'order_flow' not in quality.disabled:
            delta=f.bucket.delta_percent*side
            cvd=f.cvd_change_5m*side
            divergence=f.latest_cvd_divergence
            against=bool(divergence and divergence.confirmed and divergence.timestamp<=frame.timestamp and divergence.direction==('BEARISH' if side==1 else 'BULLISH'))
            groups['ORDER_FLOW']=min(1,(.5 if delta<0 else 0)+(.3 if cvd<0 else 0)+(.2 if against else 0))
            (exit if groups['ORDER_FLOW'] else hold).append('Continuous Delta/CVD oppose position' if groups['ORDER_FLOW'] else 'Continuous Delta/CVD support position')
        if 'oi' not in quality.disabled:
            unfavorable=d.price_oi_state==('PRICE_DOWN_OI_UP' if side==1 else 'PRICE_UP_OI_UP')
            relevant='liquidations' not in quality.disabled and d.liquidations.side==('LONG' if side==1 else 'SHORT') and d.liquidations.intensity in {'HIGH','EXTREME'}
            groups['DERIVATIVES']=1 if unfavorable or relevant else 0
            (exit if groups['DERIVATIVES'] else hold).append('Price/OI or observed liquidations oppose position' if groups['DERIVATIVES'] else 'No opposing price/OI expansion')
        ind=frame.indicators;market=frame.market;atr=ind.volatility.atr
        references=[v for v in [ind.volume.vwap,market.volume_profile.poc] if v is not None]
        if references:
            groups['PRICE_LOCATION']=sum((frame.candle.close-v)*side<0 for v in references)/len(references)
            if groups['PRICE_LOCATION']:exit.append('Confirmed close lost VWAP/POC references')
            else:hold.append('VWAP/POC location supportive')
        if ind.momentum.rsi is not None:
            # An overbought LONG RSI is not exit evidence; momentum remains one capped group.
            groups['MOMENTUM']=.5 if (ind.momentum.rsi-50)*side<0 else 0
            if groups['MOMENTUM']:exit.append('Momentum below directional midpoint')
        if ind.volume.relative_volume is not None:
            groups['VOLUME']=min(1,ind.volume.relative_volume/2) if (frame.candle.close-frame.candle.open)*side<0 else 0
        levels=[v for v in [plan.invalidation_level,plan.stop_loss,*position.targets,market.volume_profile.poc,market.volume_profile.vah,market.volume_profile.val] if v is not None]
        liquidity=[l.price for l in market.structure.liquidity_levels]
        levels+=liquidity
        ext=market.price_position.ema20.atr
        extended=bool(ext is not None and ext*side>=config.partial_extension_atr)
        near=bool(atr and any(abs(position.current_price-v)<=atr*config.liquidity_near_atr for v in liquidity+list(position.targets)))
        shock=market.volatility_state=='EXTREME'
        warnings+=list(quality.reasons)
    coverage=sum(w for k,w in config.exit_weights.items() if groups[k] is not None)/100
    score=round(sum(config.exit_weights[k]*v for k,v in groups.items() if v is not None),2) if usable and coverage>=config.min_evidence_coverage else None
    denominator=sum(config.health_weights[k] for k,v in groups.items() if v is not None)
    health=round(sum(config.health_weights[k]*(1-v) for k,v in groups.items() if v is not None)/denominator*100,2) if score is not None and denominator else None
    confirmed=bool(usable and choch and bos and lost and score is not None and score>=config.exit_confirmation_score)
    partial=bool(usable and state=='THESIS_VALID' and not structural and extended and near and shock and position.current_R is not None and position.current_R>=config.partial_min_r)
    exit_state='EXIT_CONFIRMATION' if confirmed else 'THESIS_BROKEN' if state=='THESIS_INVALIDATED' else 'TAKE_PARTIAL_PROFIT' if partial else 'EXIT_WATCH' if score is not None and score>=config.exit_watch_score else 'TIGHTEN_PROTECTION' if extended and state=='THESIS_VALID' else 'HOLD_WITH_CAUTION' if structural or not usable or warnings else 'HOLD'
    health_state='THESIS_BROKEN' if state=='THESIS_INVALIDATED' else 'AT_RISK' if confirmed or not usable else 'WEAKENING' if structural or (score is not None and score>=config.exit_watch_score) else 'HEALTHY_BUT_EXTENDED' if extended else 'HEALTHY'
    if not usable:groups={k:None for k in groups};coverage=0;score=health=None
    early=early_exit.detect(position,score,state,structural,coverage,config,full_exit)
    if early=='HIGH':warnings.append('EARLY_EXIT_RISK: profitable full close without confirmed structural exit evidence; not an emotion diagnosis')
    return PositionDecisionSnapshot(symbol=position.symbol,position_id=position.id,timestamp=now,position_health_score=health,position_health_state=health_state,exit_score=score,exit_state=exit_state,early_exit_risk=early,thesis_state=state,current_R=position.current_R,MFE_R=position.MFE,MAE_R=position.MAE,evidence_to_hold=tuple(hold),evidence_to_exit=tuple(exit),warnings=tuple(warnings),important_levels=tuple(sorted(set(levels))),suggested_protection_level=trailing.reference(position,frame,mode,config,manual) if usable else None,suggested_partial_fraction=config.partial_fraction if partial else None,data_quality=quality.sources if quality else {'market':'UNAVAILABLE'},evidence_coverage=coverage,groups=groups)
