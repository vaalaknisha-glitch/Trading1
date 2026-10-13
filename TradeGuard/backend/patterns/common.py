from dataclasses import dataclass
from datetime import timedelta
from .models import PatternResult,Group


def direction(value):
    return 'BULLISH' if 'BULLISH' in str(value) else 'BEARISH' if 'BEARISH' in str(value) else 'NEUTRAL'

def opposite(value):return 'BEARISH' if value=='BULLISH' else 'BULLISH' if value=='BEARISH' else 'NEUTRAL'


@dataclass
class Context:
    frame: object
    history: list
    config: object
    quality: object

    @property
    def candle(self):return self.frame.candle
    @property
    def structure(self):return self.frame.market.structure
    @property
    def atr(self):return self.frame.indicators.volatility.atr
    @property
    def trend(self):return direction(self.structure.trend_state)
    @property
    def body_direction(self):return 'BULLISH' if self.candle.close>self.candle.open else 'BEARISH' if self.candle.close<self.candle.open else 'NEUTRAL'

    def events(self,*types):
        cutoff=self.frame.timestamp-timedelta(minutes=int(self.candle.interval)*self.config.pattern_window)
        return [e for e in self.structure.recent_events if e.confirmed and cutoff<=e.confirmation_timestamp<=self.frame.timestamp and e.type in types]

    def ready(self,source):return source not in self.quality.disabled

    def result(self,kind,direction,state,source,*,level=None,levels=(),support=(),against=(),waiting=(),stage=''):
        weights=self.config.setup_group_weights[kind]
        return PatternResult(id=f'{kind}:{source}',symbol=self.candle.symbol,interval=self.candle.interval,timestamp=self.frame.timestamp,
            pattern_type=kind,direction=direction,state=state,stage=stage,confirmed_at=self.frame.timestamp if state=='CONFIRMED' else None,reference_price=self.candle.close,invalidation_level=level,important_levels=tuple(levels),
            evidence_for=tuple(support),evidence_against=tuple(against),required_missing_confirmations=tuple(waiting),
            data_quality=self.quality,expected_groups=tuple(Group(k) for k in weights))

    def holds(self,level,d):return self.candle.close>level if d=='BULLISH' else self.candle.close<level
    def touches(self,level):return self.atr is not None and self.candle.low<=level+self.atr*self.config.retest_atr and self.candle.high>=level-self.atr*self.config.retest_atr


def event_candidate(ctx,kind,event,d=None,needs_structure=False):
    d=d or event.direction or ('BEARISH' if event.side=='HIGH' else 'BULLISH')
    aligned=ctx.trend==d
    state='CONFIRMED' if aligned and not needs_structure else 'CONFIRMING'
    # A sweep by itself can only be a watch; require a later directional break.
    if needs_structure:
        aligned=any(e.direction==d and e.confirmation_timestamp>event.confirmation_timestamp for e in ctx.events('BOS','CHOCH'))
        state='CONFIRMED' if aligned else 'DEVELOPING'
    return ctx.result(kind,d,state,event.id,level=event.wick_extreme or event.level,levels=[event.level] if event.level else [],
        support=[f'Confirmed {event.type} at {event.level}',f'{d} structure confirmation'] if aligned else [f'Confirmed {event.type} at {event.level}'],
        waiting=[] if aligned else [f'Later {d} structure break; the event alone is insufficient'])
