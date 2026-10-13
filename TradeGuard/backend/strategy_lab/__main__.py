"""Evaluate one explicit fixture from local Parquet only; never downloads."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from backend.market.models import Candle, utc_datetime
from backend.market.storage import ParquetCandleStore
from .models import StrategyDefinition, MINUTES
from .evaluator import Evaluator
from .formatting import pretty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    search = sub.add_parser('search', help='Frozen structured random search on TRAIN only')
    search.add_argument('config', type=Path)
    search.add_argument('--budget', type=int)
    search.add_argument('--seed', type=int)
    search.add_argument('--resume', action='store_true')
    search.add_argument('--stop-after', type=int, help='Checkpoint after N candidates, without changing frozen budget')
    evaluate = sub.add_parser('evaluate')
    evaluate.add_argument('strategy', type=Path)
    evaluate.add_argument('--symbol', default='ADAUSDT')
    evaluate.add_argument('--cache', type=Path, default=Path('data/shadow_replay_60d/candles'))
    evaluate.add_argument('--start', required=True)
    evaluate.add_argument('--end', required=True)
    evaluate.add_argument('--output', type=Path, help='New output directory; existing directory is never overwritten')
    args = parser.parse_args()
    if args.command == 'search':
        from .search import run_search
        from .search_space import SearchConfig
        values = json.loads(args.config.read_text(encoding='utf-8'))
        if args.budget is not None:
            values['budget'] = args.budget
        if args.seed is not None:
            values['seed'] = args.seed
        result = run_search(SearchConfig.model_validate(values), resume=args.resume, stop_after=args.stop_after)
        print(json.dumps(result, indent=2))
        return
    started = perf_counter()
    strategy = StrategyDefinition.model_validate_json(args.strategy.read_text(encoding='utf-8'))
    end = utc_datetime(args.end)
    timeframes = {strategy.entry_timeframe} | {c.timeframe for c in strategy.conditions} | {c.right_source.timeframe for c in strategy.conditions if c.right_source}
    store = ParquetCandleStore(args.cache)
    candles = {}
    for tf in sorted(timeframes):
        frame = store.read(args.symbol, str(MINUTES[tf]))
        candles[tf] = [Candle.model_validate(row) for row in frame.to_dicts() if utc_datetime(row['timestamp']) < end]
    loaded = perf_counter()
    result = Evaluator(candles).evaluate(strategy, args.start, args.end)
    timing = dict(load_seconds=loaded-started, evaluation_seconds=perf_counter()-loaded,
                  total_seconds=perf_counter()-started)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        (args.output/'runtime.json').write_text(json.dumps(timing, indent=2), encoding='utf-8')
        (args.output/'strategy.txt').write_text(pretty(strategy), encoding='utf-8')
    print(json.dumps(dict(metrics=result['metrics'], signals=len(result['signals']),
                          open_positions=int(result['open_position'] is not None),
                          pending_signals=int(result['pending_signal'] is not None),
                          deterministic_sha256=result['deterministic_sha256'], timing=timing), indent=2))


if __name__ == '__main__':
    main()
