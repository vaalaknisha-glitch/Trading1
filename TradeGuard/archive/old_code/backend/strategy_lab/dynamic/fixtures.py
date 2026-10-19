"""Three synthetic technical cases. No historical performance comparison."""
from datetime import datetime, timedelta, timezone
from .models import StrategyV2
from backend.market.models import Candle


def definitions():
    base = dict(schema_version='STRATEGY_LAB_V2', name='TECHNICAL TEST ONLY', direction='LONG',
        signal_timeframe='5m', execution_timeframe='1m',
        entry_conditions=[dict(timeframe='5m', left_source='close', operator='GT', value=0)],
        initial_stop_policy=dict(kind='ATR_MULTIPLE', atr_multiple=2))
    return [StrategyV2(**base, id='fixture_a', profit_policy=dict(kind='R_MULTIPLE_TARGET', value=3)),
        StrategyV2(**base, id='fixture_b', profit_policy=dict(kind='NO_HARD_TARGET'), management_policy=dict(
            break_even=dict(enabled=True, activation_r=1), trailing=dict(enabled=True, activation_r=1.5, atr_multiple=2))),
        StrategyV2(**base, id='fixture_c', profit_policy=dict(kind='NO_HARD_TARGET'), management_policy=dict(
            partials=[dict(trigger='R_MULTIPLE',value=1,close_fraction=.5)],
            trailing=dict(enabled=True, activation_r=1.5, atr_multiple=2)))]


def candles():
    start = datetime(2026,1,1,tzinfo=timezone.utc)
    values = {76:(100,105,100,104),77:(104,108,103,107),78:(107,113,103,110),79:(110,111,98,99)}
    minute = []
    for i in range(80):
        o,h,l,c = values.get(i,(100,101,99,100))
        minute.append(Candle(symbol='FIXTURE', interval='1', timestamp=start+timedelta(minutes=i),
                            open=o,high=h,low=l,close=c,volume=10))
    five = []
    for i in range(0,80,5):
        group=minute[i:i+5]
        five.append(Candle(symbol='FIXTURE',interval='5',timestamp=group[0].timestamp,
            open=group[0].open,high=max(c.high for c in group),low=min(c.low for c in group),close=group[-1].close,volume=50))
    return {'1m':minute,'5m':five}, start+timedelta(minutes=70),start+timedelta(minutes=80)
