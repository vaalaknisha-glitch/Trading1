import hashlib
import json
from pathlib import Path
import numpy as np
from ..volume_learning import aggregate

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT/'data/ada_bot/sequence_learning/v1'
PROTOCOL = dict(version='ADA_SEQUENCE_V1', seed=101002, sequence=48,
    horizons_minutes=[30, 120, 360], hidden=24, dilations=[1,2,4,8,16], kernel=3,
    batch=256, initial_epochs=5, update_epochs=2, learning_rate=.001,
    weight_decay=.0001, threads=2, split=[.60,.70,.80,1.],
    update_memory_days=90, feature_set='168 causal candle/volume features, closed 5m/15m/1h',
    targets='future close change, maximum upward/downward excursion in current ATR; P(future close > current close)',
    scaler='initial-training median/IQR, frozen; missing median plus explicit mask',
    final='last 20% frozen evaluation, never used to update weights',
    calibration='none; raw sigmoid forecasts, assessed with Brier and fixed buckets',
    trading=False, parameter_search=False)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def targets(minutes, times, closes, atr):
    bars = aggregate(minutes, 5)
    bt = bars['time'].to_numpy()
    indices = np.searchsorted(bt, times)
    if not np.array_equal(bt[indices], times):
        raise ValueError('BAR_ALIGNMENT')
    out = np.full((len(times), 3, 3), np.nan, dtype=np.float32)
    for j, h in enumerate(PROTOCOL['horizons_minutes']):
        steps = h//5
        valid = (indices+steps < len(bt)) & np.isfinite(atr) & (atr > 0)
        idx = indices[valid]
        highs = np.lib.stride_tricks.sliding_window_view(bars['high'].to_numpy()[1:], steps).max(1)
        lows = np.lib.stride_tricks.sliding_window_view(bars['low'].to_numpy()[1:], steps).min(1)
        out[valid,j,0] = (bars['close'].to_numpy()[idx+steps]-closes[valid])/atr[valid]
        out[valid,j,1] = np.maximum(0, (highs[idx]-closes[valid])/atr[valid])
        out[valid,j,2] = np.maximum(0, (closes[valid]-lows[idx])/atr[valid])
    return out


def load():
    folder = Path(json.loads((ROOT/'data/ada_bot/evolution/current.json').read_text())['folder'])
    manifest = json.loads((folder/'features.json').read_text())
    with np.load(folder/'prepared.npz') as a:
        names = manifest['features'][:168]
        if len(names) != 168 or any(not n.startswith('f_') or n.startswith('o_') for n in names):
            raise ValueError('FEATURE_CONTRACT')
        x = a['x'][:,:168].astype(np.float32)
        times, close = a['times'].copy(), a['closes'].copy()
        y = targets(a['minutes'], times, close, a['x'][:,manifest['features'].index('f_5m_atr_fraction')]*close)
    if not np.all(np.diff(times) == 300):
        raise ValueError('NONCONTIGUOUS_FEATURES')
    # Bind to exact inputs, not only to the old manifest's historical source identity.
    h = hashlib.sha256()
    for a in (times,x,y): h.update(a.tobytes())
    return times, x, y, names, h.hexdigest()


def mature_indices(times, y, cutoff, since=None):
    eligible = (times+max(PROTOCOL['horizons_minutes'])*60 <= cutoff) & np.isfinite(y).all(axis=(1,2))
    eligible[:PROTOCOL['sequence']-1] = False
    if since is not None: eligible &= times >= since
    return np.flatnonzero(eligible)


def fit_scaler(x, indices):
    # Only feature rows available to the initial fitting phase.
    history = x[:indices[-1]+1]
    median = np.nanmedian(history, axis=0)
    q = np.nanquantile(history, [.25,.75], axis=0)
    scale = q[1]-q[0]
    return np.nan_to_num(median), np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)


def transform(x, median, scale):
    missing = ~np.isfinite(x)
    values = np.where(missing, median, x)
    return np.concatenate([np.clip((values-median)/scale,-20,20),missing.astype(float)],axis=1).astype(np.float32)
