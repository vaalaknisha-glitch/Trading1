"""Trade-preserving annotation and descriptive summaries; no filters returned."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import fsum
from statistics import median
import numpy as np
from backend.market.models import utc_datetime
from ..evaluator import trade_costs
from ..search_space import SCENARIOS
from .features import bucket


def distribution(values):
    known = [v for v in values if v is not None]
    return dict(count=len(values), available=len(known), missing=len(values)-len(known),
        **{k: float(np.quantile(known, q)) if known else None for k, q in [('p25', .25), ('median', .5), ('p75', .75), ('p90', .9)]})


def frequencies(rows, field):
    counts = Counter(r[field] for r in rows)
    return {k: dict(count=n, percent=100*n/len(rows)) for k, n in sorted(counts.items())}


def market_summary(rows):
    return dict(observations=len(rows), distributions={k: distribution([r[k] for r in rows])
        for k in ('atr_percent', 'adx', 'bb_width', 'volume_spike')},
        frequencies={k: frequencies(rows, k) for k in ('trend_alignment', 'adx_bucket', 'atr_bucket',
            'bb_bucket', 'volume_state', 'major_regime', 'full_regime')})


def annotate(trades, strategy, period, features, candles):
    times = [utc_datetime(r['timestamp']) for r in features]
    opens = [c.timestamp for c in candles]
    out = []
    for index, t in enumerate(trades):
        at = utc_datetime(t['entry_at'])
        fi = bisect_right(times, at)-1
        if fi < 0 or times[fi] != at:
            raise ValueError('Missing closed 5m state at entry')
        f = features[fi]
        maker = trade_costs(t['entry'], t['exit_price'], t['risk'], t['direction'], SCENARIOS['C_MAKER_STRESS'])
        taker = trade_costs(t['entry'], t['exit_price'], t['risk'], t['direction'], SCENARIOS['E_TAKER_STRESS'])
        if maker['gross_R'] != t['gross_R']:
            raise ValueError('Trade gross outcome changed')
        begin, finish = bisect_left(opens, at), bisect_left(opens, utc_datetime(t['exit_bar_open']))
        # Exit-bar extremes may occur after fill: exclude them, keep known fill.
        observed = [t['entry'], t['exit_price']]
        for c in candles[begin:finish]:
            observed.extend((c.high, c.low))
        side = 1 if t['direction'] == 'LONG' else -1
        excursions = [side*(p-t['entry'])/t['risk'] for p in observed]
        stop, tp = strategy.stop_loss_percent, strategy.take_profit_percent
        ratio = stop/f['atr_percent'] if f['atr_percent'] else None
        out.append(dict(candidate=strategy.id, period=period, trade_index=index, direction=t['direction'],
            entry_at=t['entry_at'], exit_at=t['exit_at'], exit_reason=t['exit_reason'],
            adx=f['adx'], atr_percent=f['atr_percent'], bb_width=f['bb_width'],
            adx_bucket=f['adx_bucket'], atr_bucket=f['atr_bucket'], bb_bucket=f['bb_bucket'],
            trend_alignment=f['trend_alignment'], volume_state=f['volume_state'],
            major_regime=f['major_regime'], full_regime=f['full_regime'],
            stop_distance_percent=stop, tp_percent=tp, stop_atr_ratio=ratio,
            stop_bucket='TIGHT' if stop <= .5 else 'MEDIUM' if stop <= 1 else 'WIDE',
            tp_bucket='SMALL' if tp <= .7 else 'MEDIUM' if tp <= 1.2 else 'LARGE',
            stop_atr_bucket=bucket(ratio, 2, 5, ('BELOW_2_ATR', '2_TO_5_ATR', 'ABOVE_5_ATR')),
            gross_R=t['gross_R'], maker_R=maker['net_R'], taker_R=taker['net_R'],
            maker_cost_R=maker['fees_R']+maker['slippage_R'], duration_seconds=t['duration_seconds'],
            mfe_R_lower_bound=max(excursions), mae_R_lower_bound=-min(excursions)))
    return out


def performance(rows):
    n = len(rows)
    def average(key):
        return fsum(r[key] for r in rows)/n if n else None
    positive = fsum(r['maker_R'] for r in rows if r['maker_R'] > 0)
    negative = -fsum(r['maker_R'] for r in rows if r['maker_R'] < 0)
    losers = [r for r in rows if r['maker_R'] < 0]
    return dict(trade_count=n, sample_status='SMALL_SAMPLE' if n < 20 else 'SUFFICIENT_SAMPLE',
        gross_expectancy_R=average('gross_R'), maker_expectancy_R=average('maker_R'), taker_expectancy_R=average('taker_R'),
        pf_maker=positive/negative if negative else None, win_rate_maker=sum(r['maker_R'] > 0 for r in rows)/n if n else None,
        median_MFE_R_lower_bound=median(r['mfe_R_lower_bound'] for r in rows) if n else None,
        median_MAE_R_lower_bound=median(r['mae_R_lower_bound'] for r in rows) if n else None,
        mean_cost_R=average('maker_cost_R'), losing_trade_count=len(losers),
        losing_sample_status='SMALL_SAMPLE' if len(losers) < 20 else 'SUFFICIENT_SAMPLE',
        losers_reached_MFE_percent={str(threshold): 100*sum(r['mfe_R_lower_bound'] >= threshold for r in losers)/len(losers) if losers else None
                                    for threshold in (.25, .5, 1.0)})


def group_performance(rows):
    result = []
    for field in ('major_regime', 'full_regime', 'adx_bucket', 'atr_bucket', 'bb_bucket', 'trend_alignment', 'volume_state'):
        groups = defaultdict(list)
        for row in rows:
            groups[row['candidate'], row['period'], row[field]].append(row)
        for (candidate, period, name), group in sorted(groups.items()):
            result.append(dict(candidate=candidate, period=period, dimension=field, bucket=name, **performance(group)))
    return result


def cost_geometry(rows):
    groups = defaultdict(list)
    for r in rows:
        for dimension in ('ALL', 'atr_bucket', 'stop_bucket', 'tp_bucket', 'stop_atr_bucket'):
            groups[r['candidate'], r['period'], dimension, 'ALL' if dimension == 'ALL' else r[dimension]].append(r)
    result = []
    for (candidate, period, dimension, name), group in sorted(groups.items()):
        result.append(dict(candidate=candidate, period=period, dimension=dimension, bucket=name,
            trade_count=len(group), sample_status='SMALL_SAMPLE' if len(group) < 20 else 'SUFFICIENT_SAMPLE',
            distributions={key: distribution([r[key] for r in group]) for key in
                ('maker_cost_R', 'stop_distance_percent', 'tp_percent', 'atr_percent', 'stop_atr_ratio')}))
    return result


def regime_drift(markets, rows, originals):
    exposure = {}
    for candidate in sorted({r['candidate'] for r in rows}):
        groups = {p: [r for r in rows if r['candidate'] == candidate and r['period'] == p] for p in markets}
        train = groups['TRAIN']
        supported = {k for k, n in Counter(r['major_regime'] for r in train).items() if n >= 20}
        train_means = {k: performance([r for r in train if r['major_regime'] == k])['maker_expectancy_R'] for k in supported}
        baseline = performance([r for r in train if r['major_regime'] in supported])['maker_expectancy_R']
        exposure[candidate] = {}
        for period, group in groups.items():
            matched = [r for r in group if r['major_regime'] in supported]
            expected = fsum(train_means[r['major_regime']] for r in matched)/len(matched) if matched else None
            actual = performance(matched)['maker_expectancy_R']
            days = 90 if period == 'TRAIN' else 60
            exposure[candidate][period] = dict(trades_per_day=len(group)/days,
                signals_per_day=originals[candidate][period]['signals']/days,
                major_regime=frequencies(group, 'major_regime'), full_regime=frequencies(group, 'full_regime'),
                supported_train_regimes=sorted(supported), matched_trades=len(matched),
                supported_exposure_percent=100*len(matched)/len(group) if group else None,
                train_reference_expectancy_R=baseline, train_means_current_exposure_R=expected,
                current_matched_expectancy_R=actual,
                mix_shift_R=expected-baseline if expected is not None and baseline is not None else None,
                within_bucket_difference_R=actual-expected if actual is not None and expected is not None else None)
    return dict(market_frequencies={p: m['frequencies'] for p, m in markets.items()}, candidate_exposure=exposure,
                interpretation='Descriptive conditional decomposition, not causation or a proposed filter. Unsupported regimes excluded with coverage shown.')
