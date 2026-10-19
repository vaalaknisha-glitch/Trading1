"""Fixed, outcome-independent regime definitions using existing indicator series."""
import math
from backend.market.models import utc_datetime
from ..models import Source
from ..search_cache import ExperimentEvaluator

PROTOCOL = dict(version='9D-A', observation_tf='5m', observations='close timestamp in [start,end)',
    adx={'WEAK': '<20', 'MEDIUM': '20..30 inclusive', 'STRONG': '>30'},
    atr_percent={'LOW': '<0.1', 'NORMAL': '0.1..0.2 inclusive', 'HIGH': '>0.2'},
    bb_width_percent={'LOW': '<1', 'NORMAL': '1..2 inclusive', 'HIGH': '>2'},
    volume_spike={'QUIET': '<1.1', 'ACTIVE': '1.1..1.5 inclusive', 'SPIKE': '>1.5'},
    stop_percent={'TIGHT': '<=0.5', 'MEDIUM': '>0.5..1', 'WIDE': '>1'},
    tp_percent={'SMALL': '<=0.7', 'MEDIUM': '>0.7..1.2', 'LARGE': '>1.2'},
    stop_atr={'BELOW_2_ATR': '<2', '2_TO_5_ATR': '2..5', 'ABOVE_5_ATR': '>5'},
    trend='Within TF: EMA20>50 and EMA50>100 and EMA50>200 bullish; inverse bearish; otherwise mixed',
    alignment='All 5m/15m/1h bullish or all bearish; otherwise mixed; missing remains unavailable',
    donchian='5m close versus PREVIOUS Donchian20 high/low, not current containing bar',
    major_regime='5m ADX bucket / 5m ATR bucket',
    full_regime='major_regime / 5m-15m-1h trend alignment',
    small_sample_below=20, loser_definition='maker-stress net_R <0',
    excursion='Lower bound from fully held bars BEFORE exit bar plus entry and known exit fill; exclude exit-bar extrema',
    exposure_comparison='All TRAIN major regimes with >=20 trades; conditional on supported regimes, show coverage; not causal')


def bucket(value, low, high, labels):
    if value is None or not math.isfinite(value):
        return 'UNAVAILABLE'
    return labels[0] if value < low else labels[1] if value <= high else labels[2]


def compare(a, b):
    if a is None or b is None:
        return 'UNAVAILABLE'
    return 'ABOVE' if a > b else 'BELOW' if a < b else 'EQUAL'


def tf_trend(e20, e50, e100, e200):
    if any(v is None for v in (e20, e50, e100, e200)):
        return 'UNAVAILABLE'
    if e20 > e50 and e50 > e100 and e50 > e200:
        return 'BULLISH'
    if e20 < e50 and e50 < e100 and e50 < e200:
        return 'BEARISH'
    return 'MIXED'


def classify(atr, adx, bb, volume, trends):
    alignment = ('UNAVAILABLE' if 'UNAVAILABLE' in trends else 'BULLISH' if all(t == 'BULLISH' for t in trends)
                 else 'BEARISH' if all(t == 'BEARISH' for t in trends) else 'MIXED')
    return dict(atr_bucket=bucket(atr, .1, .2, ('LOW', 'NORMAL', 'HIGH')),
                adx_bucket=bucket(adx, 20, 30, ('WEAK', 'MEDIUM', 'STRONG')),
                bb_bucket=bucket(bb, 1, 2, ('LOW', 'NORMAL', 'HIGH')),
                volume_state=bucket(volume, 1.1, 1.5, ('QUIET', 'ACTIVE', 'SPIKE')),
                trend_alignment=alignment)


def market_features(candles, start, end):
    """Aligned arrays are causal; no call to evaluate/scenarios/search."""
    engine = ExperimentEvaluator(candles)
    times = engine.times['5m']
    def series(indicator=None, tf='5m', **kwargs):
        return engine.aligned(Source(indicator=indicator, timeframe=tf, **kwargs), times)
    arrays = {name: series(indicator) for name, indicator in
              [('atr_percent', 'ATR_PERCENT'), ('adx', 'ADX'), ('bb_width', 'BOLLINGER_BAND_WIDTH'),
               ('volume_spike', 'VOLUME_SPIKE'), ('rsi', 'RSI')]}
    arrays['close'] = series(left_source='close')
    arrays['macd'] = series('MACD', component='macd')
    arrays['macd_signal'] = series('MACD', component='signal')
    arrays['donchian_previous_high'] = series('DONCHIAN', component='high', shift=1)
    arrays['donchian_previous_low'] = series('DONCHIAN', component='low', shift=1)
    for tf in ('5m', '15m', '1h'):
        for period in (20, 50, 100, 200):
            arrays[f'ema_{period}_{tf}'] = series('EMA', tf, parameters={'period': period})
    start, end = utc_datetime(start), utc_datetime(end)
    output = []
    for i, closed_at in enumerate(engine.data.closes['5m']):
        if not start <= closed_at < end:
            continue
        r = {k: float(v[i]) if math.isfinite(v[i]) else None for k, v in arrays.items()}
        r['timestamp'] = closed_at.isoformat()
        for tf in ('5m', '15m', '1h'):
            e20, e50, e100, e200 = (r[f'ema_{n}_{tf}'] for n in (20, 50, 100, 200))
            r[f'trend_{tf}'] = tf_trend(e20, e50, e100, e200)
            for a, b in ((20, 50), (50, 100), (50, 200)):
                r[f'ema_{a}_{b}_{tf}'] = compare(r[f'ema_{a}_{tf}'], r[f'ema_{b}_{tf}'])
        r.update(classify(r['atr_percent'], r['adx'], r['bb_width'], r['volume_spike'],
                         [r[f'trend_{tf}'] for tf in ('5m', '15m', '1h')]))
        r['price_vs_ema20'] = compare(r['close'], r['ema_20_5m'])
        r['price_vs_ema50'] = compare(r['close'], r['ema_50_5m'])
        r['macd_sign'] = compare(r['macd'], 0)
        r['macd_state'] = compare(r['macd'], r['macd_signal'])
        hi, lo = r['donchian_previous_high'], r['donchian_previous_low']
        r['donchian_state'] = ('UNAVAILABLE' if hi is None or lo is None else
                              'BREAKOUT_UP' if r['close'] > hi else 'BREAKOUT_DOWN' if r['close'] < lo else 'INSIDE')
        r['major_regime'] = r['adx_bucket']+'/'+r['atr_bucket']
        r['full_regime'] = r['major_regime']+'/'+r['trend_alignment']
        output.append(r)
    return output
