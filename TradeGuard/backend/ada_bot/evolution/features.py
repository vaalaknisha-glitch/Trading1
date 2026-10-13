"""Reuse causal indicator/structure calculations and Binance taker-volume features."""
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from backend.market.models import Candle
from backend.indicators.common import State
from backend.indicators import volume
from backend.strategy_lab.opportunity.features import features as indicator_features
from ..volume_learning import load, dataset, aggregate, ROOT
from ..night_search import write


def build(minutes):
    bars, times, matrix, names = dataset(minutes)
    candles = {}
    for tf, size in [('5m', 5), ('15m', 15), ('1h', 60)]:
        frame = aggregate(minutes, size)
        candles[tf] = [Candle(symbol='ADAUSDT', interval=str(size), timestamp=int(row['time']-size*60)*1000,
            open=row['open'], high=row['high'], low=row['low'], close=row['close'], volume=row['volume'],
            turnover=0., confirmed=True) for row in frame.iter_rows(named=True)]
    indicators = indicator_features(candles)
    cols = {}
    def array(name):
        return indicators[name].cast(pl.Float64).to_numpy()
    for tf in candles:
        p = 'f_'+tf+'_'
        atr, close = array(p+'atr'), array(p+'close')
        atr = np.where(atr > 0, atr, np.nan)
        for name in ('rsi', 'rsi_change', 'adx', 'adx_change', 'bb_width', 'ema20_above_50',
                     'swing_low_higher', 'swing_high_higher'):
            cols[p+name] = array(p+name)
        for name in ('macd', 'macd_hist', 'macd_change', 'macd_hist_change'):
            cols[p+name+'_atr'] = array(p+name)/atr
        for period in (20, 50, 200):
            cols[p+f'ema{period}_distance_atr'] = array(p+f'ema{period}_distance_atr')
            cols[p+f'ema{period}_slope_atr'] = array(p+f'ema{period}_slope')/atr
        for side in ('low', 'high'):
            cols[p+'confirmed_'+side+'_distance_atr'] = (close-array(p+'swing_'+side+'_price'))/atr
        for side in ('low', 'high'):
            cols[p+'donchian_'+side+'_distance_atr'] = (close-array(p+'donchian_'+side))/atr
        state = State(); values = []
        for candle in candles[tf]:
            values.append(volume.calculate(candle, state))
            state.previous = candle; state.count += 1
        source_times = np.array([c.timestamp.timestamp()+int(c.interval)*60 for c in candles[tf]])
        indices = np.searchsorted(source_times, times, side='right')-1
        for name in ('vwap', 'cmf', 'volume_zscore'):
            source = np.array([getattr(v, name) for v in values], dtype=float)
            aligned = source[np.maximum(0, indices)].copy(); aligned[indices < 0] = np.nan
            cols[p+(name+'_distance_atr' if name == 'vwap' else name)] = (close-aligned)/atr if name == 'vwap' else aligned
    # Existing 1h volume features use '60m'; expose one consistent timeframe spelling.
    names = [name.replace('f_60m_', 'f_1h_') for name in names]
    extra_names = sorted(cols)
    x = np.column_stack([matrix]+[cols[name] for name in extra_names])
    x[~np.isfinite(x)] = np.nan
    return times, x, names+extra_names, bars['close'].to_numpy()


def prepare(folder, notify=print):
    path = folder/'prepared.npz'
    manifest_path = folder/'features.json'
    files = sorted((ROOT/'binance_backtests/cache').glob('*.json'))
    sources = hashlib.sha256()
    for file in files:
        sources.update(file.name.encode()); sources.update(file.read_bytes())
    source_hash = sources.hexdigest()
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['source_sha256'] != source_hash:
            raise ValueError('Cache changed: cannot resume same experiment with different market data')
        notify('Подготовленные признаки загружены из кеша.')
        loaded = np.load(path)
        return {k: loaded[k] for k in loaded.files}, manifest
    notify('Расчёт индикаторов и подтверждённых уровней. Выполняется один раз.')
    minutes, _ = load(ROOT/'binance_backtests/cache')
    times, x, names, closes = build(minutes)
    keep = times >= minutes[0, 0]+3*86400
    data = dict(minutes=minutes, times=times[keep], x=x[keep], closes=closes[keep])
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez(handle, **data)
    path.with_suffix('.tmp').replace(path)
    manifest = dict(source_sha256=source_hash, features=names, feature_count=len(names), rows=int(keep.sum()),
        source='cached Binance ADAUSDT 1m klines', unavailable=['OI', 'liquidations', 'orderbook', 'BTC context'],
        missing_fraction={name: float(np.isnan(data['x'][:, j]).mean()) for j, name in enumerate(names)})
    write(manifest_path, manifest)
    return data, manifest
