"""Frozen complete-policy sampling and single-coordinate neighborhoods."""
import hashlib
import json
import random
from datetime import timedelta
from ..models import Condition, Source
from ..dynamic.models import StrategyV2
from ..search_space import SCENARIOS

COSTS = {k: SCENARIOS[v] for k,v in [('GROSS','A_GROSS'),('MAKER_STRESS','C_MAKER_STRESS'),('TAKER_STRESS','E_TAKER_STRESS')]}
SPACE = dict(ema_pairs=[[20,50],[20,100],[50,100],[50,200]], rsi_long=[45,50,55,60,65], adx=[15,20,25,30,35],
    atr_percent=[.05,.10,.20,.30], bb_width=[.5,1,2], fixed_stop=[.4,.6,.8,1,1.25],
    atr_stop=[1,1.25,1.5,1.75,2,2.5,3], structure_buffer=[.1,.25,.5,.75], hybrid_atr=[1,1.5,2,2.5],
    r_target=[.75,1,1.25,1.5,2,2.5,3,4], atr_target=[1,1.5,2,2.5,3,4],
    be_activation=[.5,.75,1,1.25,1.5], be_offset=[0,.05], trail_activation=[.5,.75,1,1.5,2],
    trail_atr=[.75,1,1.25,1.5,2,2.5], other_activation=[.5,1,1.5], ema=[20,50], ema_buffer=[0,.25,.5],
    partials=[[],[[1,.25]],[[1,.5]],[[1.5,.5]],[[2,.5]],[[1,.25],[2,.25]],[[1,.5],[2,.25]]],
    time_stop=[None,12,24,36,48], signal='5m', execution='1m', context=['15m','1h'], max_conditions=4,
    structure='existing confirm_swings, 5m, left=3/right=3, confirmed close only',
    optional_deltas=False, cost_filter=False)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def canonical(s):
    obj=s.model_dump(mode='json',exclude={'id','name'})
    obj['entry_conditions'].sort(key=lambda c: json.dumps(c,sort_keys=True))
    return obj

def genome_hash(s): return digest(canonical(s))

def validate(s):
    if s.signal_timeframe!='5m' or s.execution_timeframe!='1m' or len(s.entry_conditions)>4:
        raise ValueError('Bounded 5m signal / 1m execution contract')
    m=s.management_policy
    if len(m.partials)>2 or sum(p.close_fraction for p in m.partials)>1:
        raise ValueError('Partial constraints')
    if s.profit_policy.kind=='NO_HARD_TARGET' and not (m.trailing.enabled or m.max_bars):
        raise ValueError('No-target policy requires trailing or time exit')
    if m.opposite_signal_exit: raise ValueError('Unsupported opposite exit')
    return s

def generate(count=20000,seed=99051):
    rng=random.Random(seed); out={}
    while len(out)<count:
        direction=rng.choice(['LONG','SHORT']); op='GT' if direction=='LONG' else 'LT'
        tf=rng.choice(SPACE['context']); rules=[]; context=rng.randrange(6)
        if 1<=context<=4:
            a,b=SPACE['ema_pairs'][context-1]
            rules.append(Condition(timeframe=tf,indicator='EMA',parameters={'period':a},operator=op,
                right_source=Source(timeframe=tf,indicator='EMA',parameters={'period':b})))
        elif context==5:
            rules.append(Condition(timeframe=tf,left_source='close',operator=op,right_source=Source(timeframe=tf,indicator='DONCHIAN',component='high' if direction=='LONG' else 'low',shift=1)))
        momentum=rng.choice(['rsi','slope','macd','cross'])
        if momentum=='rsi':
            value=rng.choice(SPACE['rsi_long']); value=value if direction=='LONG' else 100-value
            rules.append(Condition(timeframe='5m',indicator='RSI',operator=op,value=value))
        elif momentum=='slope':
            rules.append(Condition(timeframe='5m',indicator='RSI',operator=op,right_source=Source(timeframe='5m',indicator='RSI',shift=1)))
        else:
            rules.append(Condition(timeframe='5m',indicator='MACD',component='histogram',operator=op if momentum=='macd' else ('CROSS_UP' if direction=='LONG' else 'CROSS_DOWN'),value=0))
        if rng.random()<.5: rules.append(Condition(timeframe='5m',indicator='ADX',operator='GT',value=rng.choice(SPACE['adx'])))
        vol=rng.choice(['none','ATR_PERCENT','BOLLINGER_BAND_WIDTH'])
        if vol!='none': rules.append(Condition(timeframe='5m',indicator=vol,operator='GT',value=rng.choice(SPACE['atr_percent' if vol=='ATR_PERCENT' else 'bb_width'])))
        stop=rng.choice(['FIXED_PERCENT','ATR_MULTIPLE','STRUCTURE','STRUCTURE_ATR_BUFFER','HYBRID_MAX_DISTANCE'])
        sp=dict(kind=stop)
        if stop=='FIXED_PERCENT': sp['percent']=rng.choice(SPACE['fixed_stop'])
        if stop=='ATR_MULTIPLE': sp['atr_multiple']=rng.choice(SPACE['atr_stop'])
        if stop=='HYBRID_MAX_DISTANCE': sp['atr_multiple']=rng.choice(SPACE['hybrid_atr'])
        if stop=='STRUCTURE_ATR_BUFFER': sp['atr_buffer']=rng.choice(SPACE['structure_buffer'])
        profit=rng.choice(['R_MULTIPLE_TARGET','ATR_MULTIPLE_TARGET','STRUCTURE_TARGET','NO_HARD_TARGET']); pp=dict(kind=profit)
        if profit in ('R_MULTIPLE_TARGET','ATR_MULTIPLE_TARGET'): pp['value']=rng.choice(SPACE['r_target' if profit=='R_MULTIPLE_TARGET' else 'atr_target'])
        be={} if rng.random()<.5 else dict(enabled=True,activation_r=rng.choice(SPACE['be_activation']),offset_r=rng.choice(SPACE['be_offset']))
        trail=rng.choice(['NONE','ATR','STRUCTURE','EMA']); tr={}
        if trail!='NONE':
            tr=dict(enabled=True,kind=trail,activation_r=rng.choice(SPACE['trail_activation' if trail=='ATR' else 'other_activation']))
            if trail=='ATR': tr['atr_multiple']=rng.choice(SPACE['trail_atr'])
            if trail=='EMA': tr.update(ema_period=rng.choice(SPACE['ema']),atr_buffer=rng.choice(SPACE['ema_buffer']))
        time=rng.choice(SPACE['time_stop'])
        if profit=='NO_HARD_TARGET' and trail=='NONE' and time is None: continue
        partials=[dict(trigger='R_MULTIPLE',value=v,close_fraction=q) for v,q in rng.choice(SPACE['partials'])]
        s=validate(StrategyV2(schema_version='STRATEGY_LAB_V2',id='genome',name='OFFLINE RESEARCH',direction=direction,
            signal_timeframe='5m',execution_timeframe='1m',entry_conditions=rules,initial_stop_policy=sp,profit_policy=pp,
            management_policy=dict(break_even=be,trailing=tr,partials=partials,max_bars=time,time_stop_basis='SIGNAL'),execution_policy=COSTS['MAKER_STRESS']))
        out.setdefault(genome_hash(s),s)
    return list(out.values())

def windows(start,end):
    result=[]
    while start+timedelta(days=90)<=end:
        train_end=start+timedelta(days=60); forward_end=train_end+timedelta(days=30)
        result.append(dict(train_start=start,train_end=train_end,forward_start=train_end,forward_end=forward_end))
        start+=timedelta(days=30)
    return result

def neighbors(s):
    obj=s.model_dump(mode='json'); paths=[]
    stop=s.initial_stop_policy
    if stop.kind=='ATR_MULTIPLE': paths.append((['initial_stop_policy','atr_multiple'],SPACE['atr_stop']))
    if stop.kind=='FIXED_PERCENT': paths.append((['initial_stop_policy','percent'],SPACE['fixed_stop']))
    if stop.kind=='STRUCTURE_ATR_BUFFER': paths.append((['initial_stop_policy','atr_buffer'],SPACE['structure_buffer']))
    if stop.kind=='HYBRID_MAX_DISTANCE': paths.append((['initial_stop_policy','atr_multiple'],SPACE['hybrid_atr']))
    if s.profit_policy.kind in ('R_MULTIPLE_TARGET','ATR_MULTIPLE_TARGET'):
        paths.append((['profit_policy','value'],SPACE['r_target' if s.profit_policy.kind=='R_MULTIPLE_TARGET' else 'atr_target']))
    if s.management_policy.break_even.enabled: paths.append((['management_policy','break_even','activation_r'],SPACE['be_activation']))
    if s.management_policy.trailing.enabled and s.management_policy.trailing.kind=='ATR': paths.append((['management_policy','trailing','atr_multiple'],SPACE['trail_atr']))
    for i,c in enumerate(s.entry_conditions):
        if c.indicator=='RSI' and c.value is not None: paths.append((['entry_conditions',i,'value'],sorted(SPACE['rsi_long'] if s.direction=='LONG' else [100-v for v in SPACE['rsi_long']])))
    for path,values in paths:
        old=obj
        for p in path: old=old[p]
        index=values.index(old)
        for j in (index-1,index+1):
            if not 0<=j<len(values): continue
            changed=json.loads(json.dumps(obj)); cursor=changed
            for p in path[:-1]: cursor=cursor[p]
            cursor[path[-1]]=values[j]
            yield validate(StrategyV2.model_validate(changed))
