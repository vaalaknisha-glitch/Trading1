"""Experiment-scoped causal series and aligned boolean condition cache."""
from collections import OrderedDict
import json
import numpy as np
from .evaluator import Evaluator, metrics, trade_costs
from .models import MINUTES
from .search_space import SCENARIOS


class ExperimentEvaluator(Evaluator):
    def __init__(self, candles):
        super().__init__(candles)
        self.times = {tf: np.array([int(t.timestamp()*1_000_000) for t in values], dtype=np.int64)
                      for tf, values in self.data.closes.items()}
        self.conditions = OrderedDict()
        self.cache_hits = self.cache_misses = 0

    def aligned(self, source, times):
        source_times = self.times[source.timeframe]
        values = np.array(self.data.series(source), dtype=float)
        if not len(values):
            return np.full(len(times), np.nan)
        index = np.searchsorted(source_times, times, side='right')-1
        usable = index >= 0
        usable &= times < source_times[np.maximum(index, 0)] + MINUTES[source.timeframe]*60_000_000
        index = index-source.shift
        usable &= index >= 0
        out = values[np.maximum(index, 0)].copy()
        out[~usable] = np.nan
        return out

    def condition_mask(self, condition, tf):
        key = (tf, condition.model_dump_json())
        if key in self.conditions:
            self.cache_hits += 1
            self.conditions.move_to_end(key)
            return self.conditions[key]
        self.cache_misses += 1
        at = self.times[tf]
        left = self.aligned(condition, at)
        right = self.aligned(condition.right_source, at) if condition.right_source else condition.value
        if condition.operator in ('GT', 'LT'):
            result = left > right if condition.operator == 'GT' else left < right
        else:
            times = self.times[condition.timeframe]
            index = np.searchsorted(times, at, side='right')-1
            valid = (index >= 1) & (times[np.maximum(index, 0)] == at)
            previous = times[np.maximum(index-1, 0)]
            old_left = self.aligned(condition, previous)
            old_right = self.aligned(condition.right_source, previous) if condition.right_source else condition.value
            result = valid & ((old_left <= old_right) & (left > right) if condition.operator == 'CROSS_UP'
                              else (old_left >= old_right) & (left < right))
        result.flags.writeable = False
        self.conditions[key] = result
        if len(self.conditions) > 512:
            self.conditions.popitem(last=False)
        return result

    def evaluate(self, strategy, start, end, **kwargs):
        masks = [self.condition_mask(c, strategy.entry_timeframe) for c in strategy.conditions]
        mask = np.logical_and.reduce(masks)
        return super().evaluate(strategy, start, end, _condition_mask=mask, **kwargs)

    def scenarios(self, strategy, start, end):
        gross = self.evaluate(strategy, start, end, _fingerprint=False)
        results = {}
        for name, costs in SCENARIOS.items():
            trades = [t | trade_costs(t['entry'], t['exit_price'], t['risk'], strategy.direction, costs)
                      for t in gross['closed_trades']]
            results[name] = metrics(trades)
        return dict(scenarios=results, signals=len(gross['signals']),
                    open_positions=int(gross['open_position'] is not None),
                    pending_signals=int(gross['pending_signal'] is not None))
