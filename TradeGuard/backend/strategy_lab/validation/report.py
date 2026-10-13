"""Descriptive, unranked report retaining all five cost profiles."""
import json
from ..formatting import pretty
from ..models import StrategyDefinition


def write_report(root, shortlist, validation, summaries, totals):
    lines = ['# 9C — frozen OOS validation', '',
        'No search rerun, candidate replacement or production approval. All originals remain unchanged.',
        'TRAIN/VALIDATION/FINAL reset positions independently. Combined results concatenate closed trades,',
        'not period drawdowns. Open positions are not force-closed. Maker fills and slippage remain assumptions.',
        '', '```json', json.dumps(totals, indent=2), '```', '', '## All 50: TRAIN and VALIDATION', '',
        '| Candidate | Period | Scenario | Trades | Expectancy R | PF | Max DD R | Win rate | Max loss streak |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    def number(v):
        return '—' if v is None else f'{v:.6f}'
    for row in shortlist:
        for period, result in [('TRAIN', row['result']), ('VALIDATION', validation[row['hash']]['result'])]:
            for scenario, m in result['scenarios'].items():
                lines.append(f'| {row["hash"][:12]} | {period} | {scenario} | {m["trades"]} | {number(m["net_expectancy_R"])} | {number(m["profit_factor_net"])} | {number(m["max_drawdown_R"])} | {number(m["win_rate"])} | {m["max_consecutive_losses"]} |')
    lines.extend(['', '## Original survivors: no combined ranking', ''])
    for row in summaries:
        lines.extend(['```text', pretty(StrategyDefinition.model_validate(row['strategy'])), '```',
            '```json', json.dumps({k: v for k, v in row.items() if k != 'strategy'}, indent=2), '```'])
    lines.extend(['', '## Limitations', '',
        'Single symbol, finite samples and selection bias from 3000 TRAIN candidates; neighbor tests are local diagnostics.',
        'These periods were previously studied with another TradeGuard research profile; they were excluded from 9B candidate search.',
        'This is chronological OOS for Strategy Lab, not globally never-seen market data.',
        'OHLC execution cannot establish queue priority, actual maker fills, spread/impact/funding or exact intrabar ordering.',
        'STOP_AMBIGUOUS is conservative. Defaults, costs and execution semantics are unchanged.',
        'Positive combined results cannot erase a negative individual OOS period. No strategy is guaranteed or production-ready.'])
    (root/'validation_report.md').write_text('\n'.join(lines), encoding='utf-8')
