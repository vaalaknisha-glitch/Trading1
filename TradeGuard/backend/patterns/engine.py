"""The same closed-candle sequence drives batch and incremental pattern events."""
from collections import deque
from datetime import timedelta
from backend.structure.engine import StructureEngine
from .config import Phase5Config
from .models import Frame,MultiTimeframeContext
from .common import Context
from .quality import assess
from . import breakout_retest,liquidity_sweep,false_breakout,trend_pullback,range_breakout,volume_expansion,oi_expansion,cvd_divergence,liquidation_reversal,support_resistance_rejection,volatility_breakout,reversal,continuation

DETECTORS=(breakout_retest,liquidity_sweep,false_breakout,range_breakout,trend_pullback,volume_expansion,oi_expansion,cvd_divergence,liquidation_reversal,support_resistance_rejection,volatility_breakout,continuation,reversal)


class PatternEngine:
    def __init__(self,config=None,structure_config=None):
        self.config=config or Phase5Config();self.structure=StructureEngine(structure_config)
        self.history=deque(maxlen=250);self.events=deque(maxlen=self.config.max_events);self.active={};self.last=None;self.contiguous=True
        self.invalidated={}

    def update(self,candle,*,flow=None,derivatives=None,mtf=None):
        if not candle.confirmed:return tuple(self.active.values())
        if self.last:
            if candle.timestamp==self.last.timestamp:
                if candle!=self.last:raise ValueError('Confirmed pattern input changed; explicit replay required')
                return tuple(self.active.values())
            if candle.timestamp<self.last.timestamp:raise ValueError('Pattern input must be chronological')
            self.contiguous &= candle.timestamp==self.last.timestamp+timedelta(minutes=int(candle.interval))
        self.structure.update(candle)
        frame=Frame(candle=candle,timestamp=candle.timestamp+timedelta(minutes=int(candle.interval)),market=self.structure.market_state(),
            indicators=self.structure.indicators.snapshots[-1],flow=flow,derivatives=derivatives,mtf=mtf or MultiTimeframeContext(),history_contiguous=self.contiguous)
        self.advance(frame);self.last=candle
        return tuple(self.active.values())

    def advance(self,frame):
        """Adapter for already-confirmed Phase 3 observations (also useful for replay fixtures)."""
        if not frame.candle.confirmed or frame.market.status!='CONFIRMED':return
        if self.history and frame.timestamp<=self.history[-1].timestamp:raise ValueError('Frames must advance strictly')
        ctx=Context(frame,list(self.history),self.config,assess(frame,self.config))
        candidates=[] if ctx.quality.state=='UNUSABLE' else [p for detector in DETECTORS for p in detector.detect(ctx)]
        next_active={}
        self.invalidated={key:stamp for key,stamp in self.invalidated.items() if (frame.timestamp-stamp).total_seconds()<=int(frame.candle.interval)*60*self.config.pattern_window*2}
        for p in candidates:
            if p.id in self.invalidated:continue
            old=self.active.get(p.id)
            # A confirmed retest is not erased merely because price subsequently leaves the zone.
            if old and old.state=='CONFIRMED' and p.state in {'DEVELOPING','CONFIRMING'}:p=old.model_copy(update={'timestamp':frame.timestamp,'data_quality':ctx.quality})
            if old and old.state=='CONFIRMED' and p.state=='CONFIRMED':p=p.model_copy(update={'confirmed_at':old.confirmed_at,'reference_price':old.reference_price})
            if p.invalidation_level is not None and ((p.direction=='BULLISH' and frame.candle.close<p.invalidation_level) or (p.direction=='BEARISH' and frame.candle.close>p.invalidation_level)):
                p=p.model_copy(update={'state':'INVALIDATED','evidence_against':p.evidence_against+('Invalidation crossed',)})
            if p.state=='INVALIDATED':self.invalidated[p.id]=frame.timestamp
            next_active[p.id]=p
        for key,old in self.active.items():
            if key in next_active:continue
            invalid=old.invalidation_level is not None and ((old.direction=='BULLISH' and frame.candle.close<old.invalidation_level) or (old.direction=='BEARISH' and frame.candle.close>old.invalidation_level))
            expired=(frame.timestamp-old.timestamp).total_seconds()>int(frame.candle.interval)*60*self.config.pattern_window
            if invalid or expired:
                if invalid:self.invalidated[key]=frame.timestamp
                p=old.model_copy(update={'timestamp':frame.timestamp,'state':'INVALIDATED' if invalid else 'WEAKENING','evidence_against':old.evidence_against+('Invalidation crossed' if invalid else 'Pattern observation expired',)})
                if old.state!=p.state:self.events.append(p)
            elif old.state=='CONFIRMED':next_active[key]=old
        for key,p in next_active.items():
            old=self.active.get(key)
            if old is None or old.state!=p.state or old.stage!=p.stage:self.events.append(p)
        self.active=dict(list(next_active.items())[-100:]);self.history.append(frame)


def calculate_batch(candles,config=None,*,observations=None):
    engine=PatternEngine(config)
    for c in candles:engine.update(c,**((observations or {}).get(c.timestamp,{})))
    return tuple(engine.events)


def observed_patterns(engine,frame):
    """Common point-in-time overlay used by live observation and historical replay."""
    quality=assess(frame,engine.config)
    ctx=Context(frame,list(engine.history)[:-1],engine.config,quality)
    patterns={p.id:p for p in engine.active.values()}
    for detector in (() if quality.state=='UNUSABLE' else DETECTORS):
        for p in detector.detect(ctx):
            if p.id in engine.invalidated:continue
            old=patterns.get(p.id)
            if old and old.state=='CONFIRMED' and p.state in {'CONFIRMED','CONFIRMING','DEVELOPING'}:
                p=old.model_copy(update={'data_quality':quality})
            patterns[p.id]=p
    return list(patterns.values())
