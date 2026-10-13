"""Causal structure state machine: only confirmed candles can commit events."""
from collections import deque
from collections.abc import Iterable
from math import isfinite, fsum
from backend.market.models import Candle
from backend.indicators import IndicatorEngine
from .models import StructureConfig, StructureSnapshot, StructureEvent, TrendState, LiquidityLevel, MarketStateSnapshot
from .swings import confirm_swings, close_time
from .trend import classify, structural_trend
from .levels import ZoneBook
from .liquidity import PeriodLevels, equal_levels, sweep_details
from .ranges import detect_range
from .market_state import price_position, describe
from .volume_profile import calculate_profile, summarize


class StructureEngine:
    def __init__(self, config:StructureConfig|None=None, *, daily_history:Iterable[Candle]=()):
        self.config=config or StructureConfig()
        self.candles=deque(maxlen=self.config.retained_candles)
        self.swings=deque(maxlen=self.config.max_swings)
        self.events=deque(maxlen=self.config.max_events)
        self.indicators=IndicatorEngine(retain=2)
        self.periods=PeriodLevels(daily_history)
        self.zones=ZoneBook(self.config)
        self.trend_state=TrendState.UNDEFINED
        self.protected_high=self.protected_low=None
        self.last_bos=self.last_choch=None
        self.active_range=None
        self._broken=set();self._attempts=[];self._equal=[]
        self._latest=None;self._confirmed=None;self._start=None;self._count=0
        self._epoch=None;self._last_labels={};self._atr_values=deque(maxlen=50)
        self._previous_indicator=None;self._confirmed_indicator=None
        self._regime='BASE';self._regime_before='BASE'
        self._snapshot=None;self._profile_cache=None
        self.revision=0

    def _event(self,kind,c,**fields):
        identity=f'{kind}:{c.timestamp.isoformat()}:{fields.get("source_pivot","")}:{fields.get("side","")}:{fields.get("level","")}:{fields.get("source_level_type","")}'
        event=StructureEvent(id=identity,type=kind,timestamp=c.timestamp,confirmation_timestamp=close_time(c),**fields)
        self.events.append(event)
        return event

    def _last_swing(self,side):
        return next((s for s in reversed(self.swings) if s.side==side),None)

    def _liquidity(self,timestamp):
        levels=self.periods.levels(timestamp)+self._equal
        for side in ['HIGH','LOW']:
            for s in [s for s in self.swings if s.side==side][-3:]:
                levels.append(LiquidityLevel(id=s.id,type='SWING_'+side,side=side,price=s.price,known_since=s.confirmation_timestamp))
        return levels

    def _attempt(self,event,c):
        self._attempts.append({'event':event,'index':self._count,'outside':1})
        self._attempts=self._attempts[-100:]

    def _break(self,c,swing,direction,kind,atr):
        self._broken.add(swing.id)
        distance=abs(c.close-swing.price)
        event=self._event(kind,c,direction=direction,side=swing.side,level=swing.price,broken_level=swing.price,
                          breakout_price=c.close,pivot_timestamp=swing.pivot_timestamp,source_pivot=swing.id,
                          breakout_timestamp=c.timestamp,source_level_type='PROTECTED' if kind=='CHOCH' else 'SWING_'+swing.side,
                          previous_structure_state=str(self.trend_state),break_distance_percent=100*distance/abs(swing.price) if swing.price else None,
                          break_distance_atr=distance/atr if atr else None)
        self._attempt(event,c)
        if kind=='CHOCH':
            self.last_choch=event;self._epoch=close_time(c);self.trend_state=TrendState.UNDEFINED
            self.protected_high=self.protected_low=None
        else:
            self.last_bos=event
            if direction=='BULLISH' and 'BULLISH' in str(self.trend_state):self.protected_low=self._last_swing('LOW')
            if direction=='BEARISH' and 'BEARISH' in str(self.trend_state):self.protected_high=self._last_swing('HIGH')

    def update(self,c:Candle) -> StructureSnapshot:
        if c.interval not in {'1','5','15','60','240'}:raise ValueError('Unsupported structure timeframe')
        if any(v is None or not isfinite(v) for v in [c.open,c.high,c.low,c.close,c.volume]):raise ValueError('Finite OHLCV required')
        if c.volume<0 or c.low>min(c.open,c.close) or c.high<max(c.open,c.close):raise ValueError('Invalid OHLCV')
        if self._latest is not None and (c.symbol,c.interval)!=(self._latest.symbol,self._latest.interval):raise ValueError('One structure engine per market/timeframe')
        if self._confirmed is not None and c.timestamp<=self._confirmed.timestamp:
            if c==self._confirmed:return self._snapshot
            raise ValueError('Confirmed candles are immutable; correction requires explicit fresh replay')
        if self._latest is not None:
            if c.timestamp<self._latest.timestamp:raise ValueError('Out-of-order candle')
            if c.timestamp>self._latest.timestamp and not self._latest.confirmed:raise ValueError('Missing closed candle; backfill before append')
            if c==self._latest:return self._snapshot
        ind=self.indicators.update(c)
        self._latest=c.model_copy();self._start=self._start or c.timestamp
        self._profile_cache=None;self.revision+=1
        if c.confirmed:
            previous=self._confirmed
            # Calendar boundaries are rolled at this candle; only completed earlier days are exposed.
            self.periods.update(c)
            atr=self._confirmed_indicator.volatility.atr if self._confirmed_indicator else None
            known=self._liquidity(c.timestamp)
            for details in sweep_details(c,previous,known,atr):self._event('LIQUIDITY_SWEEP',c,**details)
            remaining=[]
            for attempt in self._attempts:
                event=attempt['event'];age=self._count-attempt['index']
                back=c.close<=event.level if event.direction=='BULLISH' else c.close>=event.level
                if back and age<=self.config.failure_window:
                    self._event('FALSE_BREAKOUT',c,direction=event.direction,level=event.level,close=c.close,
                                source_level_type=event.source_level_type,related_event_id=event.id)
                elif not back and age<self.config.failure_window and attempt['outside']+1<self.config.acceptance_bars:
                    attempt['outside']+=1;remaining.append(attempt)
            self._attempts=remaining
            protected=self.protected_low if 'BULLISH' in str(self.trend_state) else self.protected_high if 'BEARISH' in str(self.trend_state) else None
            choch=False
            if protected and protected.id not in self._broken:
                choch=(protected.side=='LOW' and c.close<protected.price) or (protected.side=='HIGH' and c.close>protected.price)
                if choch:self._break(c,protected,'BEARISH' if protected.side=='LOW' else 'BULLISH','CHOCH',atr)
            if not choch:
                for side,direction in [('HIGH','BULLISH'),('LOW','BEARISH')]:
                    swing=self._last_swing(side)
                    if swing and swing.id not in self._broken and ((side=='HIGH' and c.close>swing.price) or (side=='LOW' and c.close<swing.price)):
                        self._break(c,swing,direction,'BOS',atr)
            if self.active_range:
                r=self.active_range
                if c.close>r.range_high or c.close<r.range_low:
                    direction='BULLISH' if c.close>r.range_high else 'BEARISH'
                    event=self._event('RANGE_BREAK',c,direction=direction,level=r.range_high if direction=='BULLISH' else r.range_low,
                                      breakout_price=c.close,breakout_timestamp=c.timestamp,source_level_type='RANGE')
                    self._attempt(event,c);self.active_range=None
                else:self.active_range=r.model_copy(update={'last_timestamp':c.timestamp})
            for zone in self.zones.visible():
                if previous is not None and ((previous.close<=zone.upper_bound and c.close>zone.upper_bound) or (previous.close>=zone.lower_bound and c.close<zone.lower_bound)):
                    direction='BULLISH' if c.close>zone.upper_bound else 'BEARISH'
                    event=self._event('ZONE_BREAK',c,direction=direction,level=zone.upper_bound if direction=='BULLISH' else zone.lower_bound,
                                      breakout_price=c.close,source_level_type='ZONE')
                    self._attempt(event,c)
            self.zones.update(c,previous)
            self.candles.append(c.model_copy());new=confirm_swings(self.candles,self.config)
            for swing in new:
                swing=classify(swing,self._last_swing(swing.side));self.swings.append(swing)
                if swing.classification in {'HH','HL','LH','LL'}:self._last_labels[swing.classification]=swing
                self._event('SWING_'+swing.side,c,side=swing.side,level=swing.price,pivot_timestamp=swing.pivot_timestamp,
                            source_pivot=swing.id,classification=swing.classification)
                self.zones.add(swing,ind.volatility.atr)
            if new:
                self._equal=equal_levels(list(self.swings),ind.volatility.atr,self.config)
                eligible=[s for s in self.swings if self._epoch is None or s.confirmation_timestamp>self._epoch]
                self.trend_state=structural_trend(eligible)
                if 'BULLISH' in str(self.trend_state):
                    self.protected_high=None
                    if self.protected_low is None or any(s.classification=='HH' for s in new):self.protected_low=self._last_swing('LOW')
                elif 'BEARISH' in str(self.trend_state):
                    self.protected_low=None
                    if self.protected_high is None or any(s.classification=='LL' for s in new):self.protected_high=self._last_swing('HIGH')
                self._broken.intersection_update(s.id for s in self.swings)
            if self.active_range is None:self.active_range=detect_range(list(self.candles),list(self.swings),ind.volatility.atr,self.config)
            self._count+=1;self._confirmed=c.model_copy()
            self._previous_indicator=self._confirmed_indicator;self._confirmed_indicator=ind
            self._regime_before=self._regime
            if ind.volatility.atr is not None:self._atr_values.append(ind.volatility.atr)
        self._snapshot=self._make_snapshot(ind)
        state=self._description(ind,self._snapshot)
        if c.confirmed:self._regime=state['regime']
        return self._snapshot

    def _description(self,ind,snapshot):
        position=snapshot.price_position
        previous=self._previous_indicator if self._latest.confirmed else self._confirmed_indicator
        baseline=fsum(self._atr_values)/len(self._atr_values) if len(self._atr_values)>=20 else None
        return describe(ind,previous,snapshot,position,baseline,self._regime_before if self._latest.confirmed else self._regime,abs(self._latest.close-self._latest.open))

    def _make_snapshot(self,ind):
        c=self._latest;levels=self._liquidity(self._confirmed.timestamp if self._confirmed else c.timestamp)
        values={l.type:l.price for l in levels};zones=self.zones.visible()
        trend=str(self.trend_state)
        phase='RANGING' if self.active_range else 'TRENDING' if 'BULLISH' in trend or 'BEARISH' in trend else 'TRANSITION' if self.last_choch or trend=='RANGE' else 'UNDEFINED'
        snapshot=StructureSnapshot(symbol=c.symbol,interval=c.interval,timestamp=c.timestamp,
            confirmed_candle_timestamp=self._confirmed.timestamp if self._confirmed else None,status='CONFIRMED' if c.confirmed else 'PROVISIONAL',
            history_start=self._start,bars_processed=self._count,trend_state=self.trend_state,
            structure_state='TRANSITION' if self._epoch and self.trend_state==TrendState.UNDEFINED else trend,market_phase=phase,
            last_swing_high=self._last_swing('HIGH'),last_swing_low=self._last_swing('LOW'),
            last_hh=self._last_labels.get('HH'),last_hl=self._last_labels.get('HL'),last_lh=self._last_labels.get('LH'),last_ll=self._last_labels.get('LL'),
            protected_high=self.protected_high,protected_low=self.protected_low,last_bos=self.last_bos,last_choch=self.last_choch,
            support_zones=tuple(z for z in zones if z.role in {'SUPPORT','MIXED'}),resistance_zones=tuple(z for z in zones if z.role in {'RESISTANCE','MIXED'}),
            previous_day_high=values.get('PDH'),previous_day_low=values.get('PDL'),previous_week_high=values.get('PWH'),previous_week_low=values.get('PWL'),
            equal_highs=tuple(l for l in self._equal if l.side=='HIGH'),equal_lows=tuple(l for l in self._equal if l.side=='LOW'),
            liquidity_levels=tuple(levels),active_range=self.active_range,
            recent_liquidity_events=tuple(e for e in self.events if e.type=='LIQUIDITY_SWEEP')[-20:],recent_events=tuple(self.events)[-200:])
        position=price_position(ind,snapshot,self.config)
        return snapshot.model_copy(update={'price_position':position,'extension_state':position.extension_state})

    def profile(self,**kwargs):
        rows=list(self.candles)
        if self._latest and not self._latest.confirmed:rows.append(self._latest)
        defaults=dict(bins=self.config.profile_bins,bars=self.config.profile_bars,value_area=self.config.value_area,
                      hvn_factor=self.config.hvn_factor,lvn_factor=self.config.lvn_factor)
        defaults.update(kwargs)
        return calculate_profile(rows,**defaults)

    def snapshot(self):
        if self._snapshot is None:raise ValueError('No candles')
        if self._profile_cache is None:self._profile_cache=self.profile()
        ind=self.indicators.snapshots[-1]
        return self._snapshot.model_copy(update={'volume_profile_summary':summarize(self._profile_cache,ind.close,ind.volatility.atr)})

    def market_state(self):
        s=self.snapshot();ind=self.indicators.snapshots[-1]
        description=self._description(ind,s)
        return MarketStateSnapshot(symbol=s.symbol,interval=s.interval,timestamp=s.timestamp,status=s.status,
              trend_state=s.trend_state,structure_state=s.structure_state,extension_state=s.extension_state,
              structure=s,price_position=s.price_position,volume_profile=s.volume_profile_summary,**description)


def calculate_batch(candles:Iterable[Candle],config:StructureConfig|None=None,*,daily_history=()):
    engine=StructureEngine(config,daily_history=daily_history)
    snapshots=[]
    for c in candles:snapshots.append(engine.update(c))
    return snapshots,list(engine.events)
