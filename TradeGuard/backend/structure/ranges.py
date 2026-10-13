"""Conservative confirmed-pivot range detector, with fixed bounds once activated."""
from backend.market.models import Candle
from .models import RangeSnapshot, StructureConfig, Swing
from .swings import close_time


def detect_range(candles:list[Candle],swings:list[Swing],atr:float|None,config:StructureConfig):
    rows=candles[-config.range_window:]
    if len(rows)<config.range_min_bars or not atr:return None
    recent=[s for s in swings if s.pivot_timestamp>=rows[0].timestamp]
    highs=[s for s in recent if s.side=='HIGH'];lows=[s for s in recent if s.side=='LOW']
    if len(highs)<config.range_touches or len(lows)<config.range_touches:return None
    high=max(s.price for s in highs);low=min(s.price for s in lows);width=high-low
    if width<=0 or width/atr>config.range_max_atr:return None
    edge=config.range_edge_atr*atr
    count_high=sum(high-s.price<=edge for s in highs)
    count_low=sum(s.price-low<=edge for s in lows)
    if min(count_high,count_low)<config.range_touches:return None
    if abs(rows[-1].close-rows[0].close)>config.range_net_progress*width:return None
    if any(c.close<low or c.close>high for c in rows):return None
    start=min(s.pivot_timestamp for s in recent)
    duration=sum(c.timestamp>=start for c in rows)
    if duration<config.range_min_bars:return None
    middle=(high+low)/2
    confidence=min(1,(count_high+count_low)/(2*config.range_touches+2))*min(1,duration/config.range_window)
    return RangeSnapshot(range_high=high,range_low=low,range_mid=middle,width_absolute=width,
                         width_percent=100*width/middle if middle else None,width_atr=width/atr,
                         start_timestamp=start,last_timestamp=rows[-1].timestamp,
                         confirmation_timestamp=close_time(rows[-1]),touch_count_high=count_high,
                         touch_count_low=count_low,confidence=round(confidence,4))
