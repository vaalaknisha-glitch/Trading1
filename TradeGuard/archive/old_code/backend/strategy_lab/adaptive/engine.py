import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from statistics import median
from ..models import Source
from ..dynamic_search.space import genome_hash,digest
from ..dynamic_search.research import family
from ..dynamic_search.evaluate import summarize,reprice
from ..dynamic_search.space import COSTS

def screen_ok(r):
    m=r['scenarios']['MAKER_STRESS']
    return m['trades']>=3 and m['net_expectancy_R']>=-.5

def prune(items,limit):
    groups=defaultdict(list)
    for s,r in items:
        f=family(s); key=(f['entry'],f['stop'],f['trail']); m=r['scenarios']['MAKER_STRESS']
        groups[key].append(((-m['net_expectancy_R'],m['max_drawdown_R'],genome_hash(s)),s,r))
    for group in groups.values(): group.sort(key=lambda row:row[0])
    keys=sorted(groups,key=lambda k:digest(k)); output=[]
    while len(output)<limit and any(groups.values()):
        for key in keys:
            if groups[key]:
                _,s,r=groups[key].pop(0); output.append((s,r))
                if len(output)==limit: break
    return output

def pack(raw,s,retain_trades=False):
    result=summarize(raw,s); result.pop('planned_trades')
    if retain_trades:
        result['flows']={name:[reprice(p,s.direction,cost)|dict(exit_at=p['exit_events'][-1]['timestamp'],entry_at=p['entry_at']) for p in raw['closed_trades']] for name,cost in COSTS.items()}
        result['closed_positions']=raw['closed_trades']; result['open_position']=raw['open_position']
    return result

def regime(runner,start,end):
    times=runner.cache.closes['5m']; indexes=[i for i,t in enumerate(times) if start<=t<=end]
    values={}
    for name,indicator in [('median_ATR_percent','ATR_PERCENT'),('median_ADX','ADX'),('median_BB_width','BOLLINGER_BAND_WIDTH')]:
        series=runner.cache.series(Source(timeframe='5m',indicator=indicator)); xs=[series[i] for i in indexes if series[i] is not None]
        values[name]=median(xs) if xs else None
    fast=runner.cache.series(Source(timeframe='5m',indicator='EMA',parameters={'period':20}))
    slow=runner.cache.series(Source(timeframe='5m',indicator='EMA',parameters={'period':50}))
    known=[i for i in indexes if fast[i] is not None and slow[i] is not None]
    values['trend_alignment_5m_EMA20_50']={k:sum((fast[i]>slow[i] if k=='bullish' else fast[i]<slow[i] if k=='bearish' else fast[i]==slow[i]) for i in known)/len(known) if known else None for k in ['bullish','bearish','equal']}
    return values
