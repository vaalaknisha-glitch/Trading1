"""Pivots become available at the close of the rightmost confirmation candle."""
from collections.abc import Sequence
from datetime import timedelta
from backend.market.models import Candle
from .models import Swing, StructureConfig


def close_time(c: Candle):
    return c.timestamp+timedelta(minutes=int(c.interval))


def confirm_swings(candles: Sequence[Candle], config: StructureConfig) -> list[Swing]:
    size=config.pivot_left+config.pivot_right+1
    if len(candles)<size:return []
    window=list(candles)[-size:]
    pivot=window[config.pivot_left]
    peers=window[:config.pivot_left]+window[config.pivot_left+1:]
    output=[]
    for side,price,valid in [('HIGH',pivot.high,all(pivot.high>c.high for c in peers)),
                             ('LOW',pivot.low,all(pivot.low<c.low for c in peers))]:
        if valid:
            output.append(Swing(id=f'{side}:{pivot.timestamp.isoformat()}',side=side,price=price,
                                pivot_timestamp=pivot.timestamp,confirmation_timestamp=close_time(window[-1]),
                                strength=config.pivot_left+config.pivot_right,
                                pivot_left=config.pivot_left,pivot_right=config.pivot_right))
    return output
