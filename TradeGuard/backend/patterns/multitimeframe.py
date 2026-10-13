from .models import MultiTimeframeContext,TimeframeState
from .common import direction

def context(histories,as_of,entry_interval,config):
    frames={}
    required={config.macro_interval,config.primary_interval,entry_interval,config.execution_interval}
    for interval,history in histories.items():
        frame=next((f for f in reversed(history) if f.timestamp<=as_of and f.candle.confirmed),None)
        if frame:
            # One bar of publication slack; do not silently use ancient MTF context.
            if (as_of-frame.timestamp).total_seconds()>int(interval)*120:continue
            frames[interval]=TimeframeState(interval=interval,timestamp=frame.timestamp,direction=direction(frame.market.structure_state),regime=frame.market.regime)
    dominant=next((i for i in [config.macro_interval,config.primary_interval] if i in frames and frames[i].direction!='NEUTRAL'),None)
    reference=frames[dominant].direction if dominant else 'NEUTRAL'
    conflicts=tuple(f'{i}m {f.direction} conflicts with {dominant}m {reference}; may be a pullback' for i,f in frames.items() if reference!='NEUTRAL' and f.direction not in {reference,'NEUTRAL'})
    return MultiTimeframeContext(frames=frames,alignment='CONFLICTED' if conflicts else 'ALIGNED' if dominant else 'UNDEFINED',conflicts=conflicts,
        missing=tuple(sorted(required-set(frames))),dominant_timeframe=dominant,entry_timeframe_state=frames[entry_interval].direction if entry_interval in frames else 'UNAVAILABLE')
