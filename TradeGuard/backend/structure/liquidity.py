"""Known-at-the-time calendar levels, equal pivots and wick rejections."""
from datetime import timedelta, datetime, timezone
from backend.market.models import Candle
from .models import LiquidityLevel, Swing, StructureConfig
from .levels import tolerance


class PeriodLevels:
    def __init__(self, daily_history=()):
        # Optional daily OHLCV can supply older context. Never expose a day until it ends.
        self.days={c.timestamp.date():(c.high,c.low) for c in daily_history if c.confirmed}
        self._day=None;self._high=None;self._low=None;self._complete=False;self._last=None

    def update(self,c:Candle):
        day=c.timestamp.date()
        if day!=self._day:
            if self._day is not None and self._complete and self._last is not None:
                midnight=datetime.combine(day,datetime.min.time(),timezone.utc)
                if self._last.timestamp+timedelta(minutes=int(c.interval))==midnight:
                    self.days[self._day]=(self._high,self._low)
            self._day=day;self._high=c.high;self._low=c.low
            self._complete=c.timestamp.hour==c.timestamp.minute==c.timestamp.second==0
        else:
            self._high=max(self._high,c.high);self._low=min(self._low,c.low)
            if self._last.timestamp+timedelta(minutes=int(c.interval))!=c.timestamp:self._complete=False
        self._last=c
        if len(self.days)>250:
            for day in sorted(self.days)[:-250]:self.days.pop(day)

    def levels(self, timestamp):
        day=timestamp.date();previous=day-timedelta(days=1)
        week_start=day-timedelta(days=day.weekday())
        last_week=[week_start-timedelta(days=i) for i in range(7,0,-1)]
        output=[]
        def add(prefix,dates,known):
            if all(d in self.days for d in dates):
                for side,value in [('HIGH',max(self.days[d][0] for d in dates)),('LOW',min(self.days[d][1] for d in dates))]:
                    name=prefix+('H' if side=='HIGH' else 'L')
                    output.append(LiquidityLevel(id=f'{name}:{known.isoformat()}',type=name,side=side,price=value,
                                                known_since=datetime.combine(known,datetime.min.time(),timezone.utc)))
        add('PD',[previous],day)
        add('PW',last_week,week_start)
        return output


def equal_levels(swings: list[Swing],atr:float|None,config:StructureConfig):
    result=[]
    for side in ['HIGH','LOW']:
        groups=[]
        for s in sorted((s for s in swings if s.side==side),key=lambda s:s.price):
            if groups and s.price-groups[-1][0].price<=tolerance(s.price,atr,config.equal_atr,config.equal_percent):groups[-1].append(s)
            else:groups.append([s])
        for group in groups:
            if len(group)<2:continue
            name='EQH' if side=='HIGH' else 'EQL'
            result.append(LiquidityLevel(id=f'{name}:{min(s.pivot_timestamp for s in group).isoformat()}',type=name,side=side,
                                        price=sum(s.price for s in group)/len(group),touches=len(group),
                                        known_since=max(s.confirmation_timestamp for s in group)))
    return result


def sweep_details(c:Candle,previous:Candle|None,levels:list[LiquidityLevel],atr:float|None):
    if previous is None:return []
    result=[];seen=set()
    for level in levels:
        key=(level.side,round(level.price,10))
        if key in seen:continue
        if level.side=='HIGH':
            valid=previous.close<=level.price and c.high>level.price and c.close<level.price
            wick=c.high;distance=c.high-level.price;direction='BEARISH'
        else:
            valid=previous.close>=level.price and c.low<level.price and c.close>level.price
            wick=c.low;distance=level.price-c.low;direction='BULLISH'
        if valid:
            seen.add(key)
            result.append(dict(side=level.side,level=level.price,source_level_type=level.type,direction=direction,
                               wick_extreme=wick,close=c.close,penetration_distance=distance,
                               penetration_atr=distance/atr if atr else None))
    return result
