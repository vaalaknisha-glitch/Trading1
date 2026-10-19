"""Descriptive reporting with counts; no selected or recommended regimes."""
from ..validation.protocol import RANGES


def write_report(root, names, markets, totals, grouped, drift):
    def number(x):
        return '—' if x is None else f'{x:.4f}'
    lines = ['# 9D-A — descriptive regime diagnostics', '',
        'Existing candidates A/B only. No search, new strategy, changed filter, exit or execution semantics.',
        'MFE/MAE are lower bounds: fully held bars before exit + known fill; exit-bar extrema excluded.',
        'Losing trades mean maker-stress net R <0. SMALL_SAMPLE means n<20.', '',
        '## Market distributions', '', '| Period | Feature | n | P25 | Median | P75 | P90 |', '|---|---|---:|---:|---:|---:|---:|']
    for p in RANGES:
        for feature, d in markets[p]['distributions'].items():
            lines.append(f'| {p} | {feature} | {d["available"]} | {number(d["p25"])} | {number(d["median"])} | {number(d["p75"])} | {number(d["p90"])} |')
    lines += ['', '## Market frequencies (%)', '', '| Dimension/bucket | TRAIN | VALIDATION | FINAL |', '|---|---:|---:|---:|']
    for dimension in ('trend_alignment', 'adx_bucket', 'atr_bucket', 'major_regime'):
        keys = sorted({k for p in RANGES for k in markets[p]['frequencies'][dimension]})
        for key in keys:
            values = [markets[p]['frequencies'][dimension].get(key, {}).get('percent', 0) for p in RANGES]
            lines.append(f'| {dimension}/{key} | '+' | '.join(number(v) for v in values)+' |')
    for h, name in names.items():
        lines += ['', f'## Candidate {name} — {h}', '',
            '| Period | n | Signals/day | Trades/day | Gross E | Maker E | Taker E | Cost R mean | MFE lower median | MAE lower median |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for p in RANGES:
            t = totals[p][h]; e = drift['candidate_exposure'][h][p]
            values = [e['signals_per_day'], e['trades_per_day'], t['gross_expectancy_R'], t['maker_expectancy_R'],
                      t['taker_expectancy_R'], t['mean_cost_R'], t['median_MFE_R_lower_bound'], t['median_MAE_R_lower_bound']]
            lines.append(f'| {p} | {t["trade_count"]} | '+' | '.join(number(v) for v in values)+' |')
        lines += ['', '| Period / major regime | n | Sample | Gross E | Maker E | Taker E | PF maker | Win rate | MFE lower median | MAE lower median | Losing n | Losers MFE≥0.25/0.5/1R (%) |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in grouped:
            if r['candidate'] == h and r['dimension'] == 'major_regime':
                values = [r[k] for k in ('gross_expectancy_R', 'maker_expectancy_R', 'taker_expectancy_R', 'pf_maker', 'win_rate_maker',
                                         'median_MFE_R_lower_bound', 'median_MAE_R_lower_bound')]
                lines.append(f'| {r["period"]}/{r["bucket"]} | {r["trade_count"]} | {r["sample_status"]} | '+
                    ' | '.join(number(v) for v in values)+f' | {r["losing_trade_count"]} | '+
                    '/'.join(number(r['losers_reached_MFE_percent'][k]) for k in ('0.25', '0.5', '1.0'))+' |')
        lines += ['', 'Conditional mix comparison (all TRAIN buckets with n≥20; never selected by profit):', '',
                  '| Period | Coverage % | TRAIN reference E | E using current mix + TRAIN means | Actual matched E | Mix difference | Within-bucket difference |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for p in RANGES:
            e = drift['candidate_exposure'][h][p]
            lines.append(f'| {p} | '+' | '.join(number(e[k]) for k in ('supported_exposure_percent', 'train_reference_expectancy_R',
                'train_means_current_exposure_R', 'current_matched_expectancy_R', 'mix_shift_R', 'within_bucket_difference_R'))+' |')
    lines += ['', '## Interpretation limits', '',
        'Associations only, not causal attribution. A deterioration inside the same coarse bucket is not explained by mix drift alone.',
        'Only two selected candidates, one symbol, and correlated market observations; market-bar count is not independent sample size.',
        'No empirical tight-stop cohort in A/B: stops are fixed at 1% and 1.25%. Cost differences therefore also confound candidate identity.',
        'Known fee/slippage arithmetic scales with inverse stop distance; ATR does not directly enter that formula.',
        'Excursion lower bounds may undercount intrabar MFE. Percentages among losers have their own denominators, often <20.',
        'Existing OOS data is now used descriptively, not as untouched data for a future V2 test.',
        'The outputs supply market-state, exposure, activity and cost context for a future research design; no new grid/filter is proposed.']
    (root/'report.md').write_text('\n'.join(lines), encoding='utf-8')
