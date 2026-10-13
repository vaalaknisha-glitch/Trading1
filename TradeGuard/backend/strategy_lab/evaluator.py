"""Single-strategy, single-position deterministic offline evaluation."""
import hashlib
from bisect import bisect_left, bisect_right
from datetime import timedelta
import json
from math import fsum
from statistics import mean, median
from backend.market.models import utc_datetime
from .models import StrategyDefinition, MINUTES
from .series import SeriesCache


def trade_costs(entry, exit_price, risk, direction, costs):
    side = 1 if direction == 'LONG' else -1
    slip = costs.slippage_bps_per_side / 10000
    fee = (costs.maker_fee_bps_per_side if costs.execution_mode == 'MAKER' else costs.taker_fee_bps_per_side) / 10000
    execution_entry = entry * (1 + side * slip)
    execution_exit = exit_price * (1 - side * slip)
    gross = side * (exit_price - entry) / risk
    fees = fee * (execution_entry + execution_exit) / risk
    slippage = slip * (entry + exit_price) / risk
    return dict(gross_R=gross, net_R=gross-fees-slippage, fees_R=fees,
                slippage_R=slippage, execution_entry=execution_entry, execution_exit=execution_exit)


def metrics(trades):
    net = [t['net_R'] for t in trades]
    gross = [t['gross_R'] for t in trades]
    durations = [t['duration_seconds'] for t in trades]
    wins, losses = sum(x > 0 for x in net), sum(x < 0 for x in net)
    positive, negative = fsum(x for x in net if x > 0), -fsum(x for x in net if x < 0)
    equity = peak = drawdown = 0.0
    win_streak = loss_streak = max_wins = max_losses = 0
    for value in net:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak-equity)
        win_streak = win_streak+1 if value > 0 else 0
        loss_streak = loss_streak+1 if value < 0 else 0
        max_wins, max_losses = max(max_wins, win_streak), max(max_losses, loss_streak)
    return dict(trades=len(trades), wins=wins, losses=losses, breakeven=len(trades)-wins-losses,
                win_rate=wins/len(trades) if trades else None,
                gross_total_R=fsum(gross), net_total_R=fsum(net),
                gross_expectancy_R=mean(gross) if trades else None,
                net_expectancy_R=mean(net) if trades else None,
                profit_factor_net=positive/negative if negative else None,
                max_drawdown_R=drawdown, max_consecutive_losses=max_losses, max_consecutive_wins=max_wins,
                average_trade_duration=mean(durations) if trades else None,
                median_trade_duration=median(durations) if trades else None,
                fees_total_R=fsum(t['fees_R'] for t in trades),
                slippage_total_R=fsum(t['slippage_R'] for t in trades),
                **{reason+'_exits': sum(t['exit_reason'] == reason for t in trades)
                   for reason in ('TP', 'STOP', 'STOP_AMBIGUOUS')})


class Evaluator:
    """Reuse this instance across explicit evaluations to reuse computed series.

    No filesystem writes, network clients, database handles or live engine imports.
    """
    def __init__(self, candles):
        self.data = SeriesCache(candles)

    def evaluate(self, strategy: StrategyDefinition, start, end, *, _condition_mask=None, _fingerprint=True):
        # Snapshot mutable nested parameter dictionaries supplied by callers.
        strategy = StrategyDefinition.model_validate_json(strategy.model_dump_json())
        start, end = utc_datetime(start), utc_datetime(end)
        if start >= end:
            raise ValueError('start must precede end')
        bars = self.data.bars[strategy.entry_timeframe]
        closes = self.data.closes[strategy.entry_timeframe]
        if not bars or bars[0].timestamp > start or closes[-1] < end:
            raise ValueError('Entry candles do not cover requested range')
        sources = [c for c in strategy.conditions] + [c.right_source for c in strategy.conditions if c.right_source]
        for source in sources:
            if source.timeframe not in self.data.bars:
                raise ValueError('Missing condition timeframe: '+source.timeframe)
            self.data.series(source)
        position = pending = None
        trades, signals = [], []
        side = 1 if strategy.direction == 'LONG' else -1
        if _condition_mask is not None and len(_condition_mask) != len(bars):
            raise ValueError('Condition mask must match entry series')
        lower = bisect_left(closes, start+timedelta(minutes=MINUTES[strategy.entry_timeframe]))
        upper = bisect_right(closes, end)
        for index in range(lower, upper):
            c, closed_at = bars[index], closes[index]
            if pending is not None:
                risk = c.open * strategy.stop_loss_percent / 100
                position = dict(signal_at=pending, entry_at=c.timestamp.isoformat(), entry=c.open,
                                risk=risk, stop=c.open-side*risk,
                                target=c.open*(1+side*strategy.take_profit_percent/100))
                pending = None
            if position is not None:
                stop = c.low <= position['stop'] if side == 1 else c.high >= position['stop']
                target = c.high >= position['target'] if side == 1 else c.low <= position['target']
                if stop or target:
                    reason = 'STOP_AMBIGUOUS' if stop and target else 'STOP' if stop else 'TP'
                    # Stop gaps fill at the worse open; target gaps capped at target.
                    exit_price = (min(c.open, position['stop']) if side == 1 else max(c.open, position['stop'])) if stop else position['target']
                    trades.append(dict(**position, direction=strategy.direction, exit_at=closed_at.isoformat(),
                        exit_bar_open=c.timestamp.isoformat(), exit_price=exit_price, exit_reason=reason,
                        duration_seconds=(closed_at-utc_datetime(position['entry_at'])).total_seconds(),
                        **trade_costs(position['entry'], exit_price, position['risk'], strategy.direction, strategy.costs)))
                    position = None
            if position is None and (bool(_condition_mask[index]) if _condition_mask is not None else
                    all(self.data.matches(condition, closed_at) for condition in strategy.conditions)):
                pending = closed_at.isoformat()
                signals.append(pending)
        result = dict(schema_version=1, profile='STRATEGY_LAB_9A', symbol=self.data.symbol,
                      start=start.isoformat(), end=end.isoformat(), strategy=strategy.model_dump(mode='json'),
                      signals=signals, closed_trades=trades, open_position=position, pending_signal=pending,
                      metrics=metrics(trades))
        if _fingerprint:
            result['deterministic_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return result
