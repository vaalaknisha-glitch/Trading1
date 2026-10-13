"""Volume family. VWAP is HLC3*volume, anchored to the UTC calendar day."""
from math import fsum, sqrt
from backend.market.models import Candle
from .common import State
from .models import VolumeIndicators


def calculate(c: Candle, state: State) -> VolumeIndicators:
    volumes = state.window('volume', c.volume, 20)
    average = relative = zscore = None
    if volumes is not None:
        average = fsum(volumes) / 20
        relative = c.volume / average if average else None
        sd = sqrt(fsum((v-average)**2 for v in volumes) / 20)
        zscore = (c.volume-average) / sd if sd else None
    obv = state.values.get('obv', 0.0)
    if state.previous is not None:
        delta = c.close - state.previous.close
        obv += c.volume if delta > 0 else -c.volume if delta < 0 else 0
    state.values['obv'] = obv
    multiplier = (2*c.close-c.high-c.low)/(c.high-c.low) if c.high != c.low else 0
    flows = state.window('cmf-flow', multiplier*c.volume, 20)
    cmf = fsum(flows)/fsum(volumes) if volumes is not None and fsum(volumes) else None
    day = c.timestamp.date()
    if state.values.get('vwap-day') != day:
        state.values.update({'vwap-day': day, 'vwap-pv': 0.0, 'vwap-volume': 0.0,
                             'vwap-complete': c.timestamp.hour == c.timestamp.minute == c.timestamp.second == 0})
    state.values['vwap-pv'] += (c.high+c.low+c.close)/3*c.volume
    state.values['vwap-volume'] += c.volume
    vwap = state.values['vwap-pv']/state.values['vwap-volume'] if state.values['vwap-volume'] else None
    return VolumeIndicators(volume=c.volume, volume_sma=average, relative_volume=relative,
                            volume_zscore=zscore, obv=obv, cmf=cmf, vwap=vwap)
