"""Cached causal inputs; unchanged 9E-A open/process state machine."""
from bisect import bisect_left, bisect_right
from collections import OrderedDict, Counter
from datetime import timedelta
from statistics import mean, median
import numpy as np
from backend.structure.swings import confirm_swings
from backend.structure.models import StructureConfig
from ..dynamic.providers import ConfirmedLevel, ConfirmedLevels, Evidence
from ..dynamic.evaluator import open_position, process_bar
from ..dynamic.state import Position
from ..search_cache import ExperimentEvaluator
from ..series import SeriesCache
from ..models import Source
from ..evaluator import trade_costs, metrics
from .space import COSTS, digest, genome_hash

class IndexedLevels(ConfirmedLevels):
    def __init__(self,levels):
        super().__init__(levels)
        self.by_kind={k:tuple(x for x in self.levels if x.kind==k) for k in ('SUPPORT','RESISTANCE')}
        self.times={k:tuple(x.confirmed_at for x in v) for k,v in self.by_kind.items()}
        self.opposing_cache=OrderedDict()

    def latest(self,direction,at):
        kind='SUPPORT' if direction=='LONG' else 'RESISTANCE'
        i=bisect_right(self.times[kind],at)-1
        return self.by_kind[kind][i].price if i>=0 else None

    def opposing(self,direction,entry,at):
        kind='RESISTANCE' if direction=='LONG' else 'SUPPORT'
        key=(direction,entry,at)
        if key in self.opposing_cache: return self.opposing_cache[key]
        end=bisect_right(self.times[kind],at)
        side=1 if direction=='LONG' else -1
        prices=[x.price for x in self.by_kind[kind][:end] if side*(x.price-entry)>0]
        value=min(prices,key=lambda p:abs(p-entry)) if prices else None
        self.opposing_cache[key]=value
        if len(self.opposing_cache)>100000: self.opposing_cache.popitem(last=False)
        return value

def structure_levels(bars):
    config=StructureConfig(); levels=[]
    size=config.pivot_left+config.pivot_right+1
    for i in range(size,len(bars)+1):
        for s in confirm_swings(bars[i-size:i],config):
            levels.append(ConfirmedLevel(id=s.id,kind='SUPPORT' if s.side=='LOW' else 'RESISTANCE',price=s.price,
                formed_at=s.pivot_timestamp,confirmed_at=s.confirmation_timestamp))
    return IndexedLevels(levels)

class CachedEvidence(Evidence):
    def __init__(self,cache,levels):
        super().__init__(cache,levels); self.values={}
    def get(self,source,at):
        key=(source.timeframe,source.indicator,tuple(source.parameters.items()))
        if key not in self.values: self.values[key]=self.cache.series(source)
        times=self.cache.closes[source.timeframe]; i=bisect_right(times,at)-1
        # Preserve SeriesCache.value stale/warmup behavior exactly.
        from ..models import MINUTES
        if i<0 or at>=times[i]+timedelta(minutes=MINUTES[source.timeframe]): return None
        return self.values[key][i]
    def atr(self,tf,at): return self.get(Source(indicator='ATR',timeframe=tf),at)
    def ema(self,tf,period,at): return self.get(Source(indicator='EMA',timeframe=tf,parameters={'period':period}),at)

class Runner:
    def __init__(self,candles,levels=None):
        self.cache=SeriesCache(candles)
        self.evidence=CachedEvidence(self.cache,levels if levels is not None else structure_levels(self.cache.bars['5m']))
        self.masker=ExperimentEvaluator.__new__(ExperimentEvaluator)
        self.masker.data=self.cache
        self.masker.times={tf:np.array([int(t.timestamp()*1000000) for t in ts],dtype=np.int64) for tf,ts in self.cache.closes.items()}
        self.masker.conditions=OrderedDict(); self.masker.cache_hits=self.masker.cache_misses=0
        self.signal_cache=OrderedDict()
        self.bars=self.cache.bars['1m']; self.opens=tuple(c.timestamp for c in self.bars)
        self.step=timedelta(minutes=1)

    def signals(self,s):
        key=digest(sorted([c.model_dump(mode='json') for c in s.entry_conditions],key=str))
        if key not in self.signal_cache:
            mask=np.logical_and.reduce([self.masker.condition_mask(c,'5m') for c in s.entry_conditions])
            self.signal_cache[key]=tuple(t for t,on in zip(self.cache.closes['5m'],mask) if on)
            if len(self.signal_cache)>4096: self.signal_cache.popitem(last=False)
        return self.signal_cache[key]

    def evaluate(self,s,start,end):
        if start>=end or self.opens[0]>start or self.opens[-1]+self.step<end: raise ValueError('Coverage')
        times=self.signals(s); lo=bisect_right(times,start); hi=bisect_right(times,end)
        times=times[lo:hi]; position=None; closed=[]; invalid=[]; signals=[]; pending=None
        i=bisect_left(self.opens,start); last=bisect_left(self.opens,end)
        while i<last:
            c=self.bars[i]
            if position is None:
                j=bisect_left(times,c.timestamp)
                if j>=len(times) or times[j]>=end: break
                i=bisect_left(self.opens,times[j]); c=self.bars[i]
                signals.append(c.timestamp.isoformat())
                try: position=open_position(s,self.evidence,c.timestamp,c.timestamp,c.open)
                except ValueError as exc:
                    invalid.append(dict(signal_at=c.timestamp.isoformat(),reason=str(exc),status='INVALID_NO_ENTRY'))
                    i+=1; continue
            process_bar(position,c,c.timestamp+self.step,s,self.evidence)
            if position.status=='CLOSED': closed.append(position.record()); position=None
            i+=1
        if position is None and times and times[-1]==end:
            pending=Position(end.isoformat(),s.direction).record(); signals.append(end.isoformat())
        return dict(schema_version='STRATEGY_LAB_V2',strategy=s.model_dump(mode='json'),start=start.isoformat(),end=end.isoformat(),
            signals=signals,closed_trades=closed,open_position=position.record() if position else None,pending_entry=pending,invalid_entries=invalid,
            metrics=dict(trades=len(closed),gross_total_R=sum(p['realized_gross_R'] for p in closed),net_total_R=sum(p['realized_net_R'] for p in closed)),
            excursion_quality='LOWER_BOUND_ON_EXIT_BAR',management_timing='CLOSE_COMMIT_NEXT_OPEN')

def reprice(p,direction,costs):
    entry,risk=p['initial_entry'],p['initial_risk']
    initial=trade_costs(entry,0,risk,direction,costs); fees=initial['fees_R']; slip=initial['slippage_R']; gross=0; remaining=1
    for event in p['exit_events']:
        if event['kind'] not in ('PARTIAL_EXIT','STOP_EXIT','TARGET_EXIT','TIME_EXIT'): continue
        qty=remaining-event['remaining_qty']; remaining=event['remaining_qty']
        full=trade_costs(entry,event['price'],risk,direction,costs)
        fees+=qty*(full['fees_R']-initial['fees_R']); slip+=qty*(full['slippage_R']-initial['slippage_R']); gross+=qty*full['gross_R']
    from datetime import datetime
    return dict(net_R=gross-fees-slip,gross_R=gross,fees_R=fees,slippage_R=slip,
        duration_seconds=(datetime.fromisoformat(p['exit_events'][-1]['timestamp'])-datetime.fromisoformat(p['entry_at'])).total_seconds(),
        exit_reason=p['exit_events'][-1]['reason'],estimated_cost_R=-trade_costs(entry,entry,risk,direction,costs)['net_R'])

def summarize(result,s):
    closed=result['closed_trades']; all_positions=closed+([result['open_position']] if result['open_position'] else [])
    scenarios={}
    for name,cost in COSTS.items():
        trades=[reprice(p,s.direction,cost) for p in closed]; m=metrics(trades)
        m.update(median_R=median([t['net_R'] for t in trades]) if trades else None,
            average_cost_R=mean([reprice(p,s.direction,cost)['estimated_cost_R'] for p in all_positions]) if all_positions else None,
            average_MFE_R=mean([p['mfe_R'] for p in closed]) if closed else None,
            average_MAE_R=mean([p['mae_R'] for p in closed]) if closed else None)
        scenarios[name]=m
    counts=Counter({k:0 for k in ['hard_target','initial_stop','break_even','atr_trailing','structure_trailing','ema_trailing','partial','time','ambiguous_exits','ambiguous_events']})
    for p in all_positions:
        stop_owner='initial_stop'
        for event in p['exit_events']:
            kind=event['kind']; reason=event['reason']
            if kind=='STOP_MOVED':
                stop_owner={'BREAK_EVEN_NEXT_BAR':'break_even','ATR_TRAIL_NEXT_BAR':'atr_trailing','STRUCTURE_TRAIL_NEXT_BAR':'structure_trailing','EMA_TRAIL_NEXT_BAR':'ema_trailing'}[reason]
            if kind=='STOP_EXIT': counts[stop_owner]+=1; counts['ambiguous_exits']+=reason=='STOP_AMBIGUOUS'
            if kind=='TARGET_EXIT': counts['hard_target']+=1
            if kind=='PARTIAL_EXIT': counts['partial']+=1
            if kind=='TIME_EXIT': counts['time']+=1
            if kind=='AMBIGUOUS_EVENT': counts['ambiguous_events']+=1
    return dict(scenarios=scenarios,signals=len(result['signals']),invalid_entries=len(result['invalid_entries']),open_positions=int(result['open_position'] is not None),
        pending_entries=int(result['pending_entry'] is not None),exit_counts=dict(counts),
        mfe_reached={str(v):mean([p['mfe_R']>=v for p in closed]) if closed else None for v in (.5,1,1.5,2)},
        planned_trades=[dict(entry_at=p['entry_at'],initial_risk=p['initial_risk'],estimated_cost_R={n:reprice(p,s.direction,c)['estimated_cost_R'] for n,c in COSTS.items()}) for p in all_positions])
