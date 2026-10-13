"""Run synthetic technical fixtures only; no search command."""
import json
from pathlib import Path
from time import perf_counter
from .fixtures import definitions, candles
from .evaluator import DynamicEvaluator


def main():
    root=Path('data/strategy_lab/dynamic/9e_a')
    root.mkdir(parents=True,exist_ok=True)
    data,start,end=candles()
    engine=DynamicEvaluator(data)
    timings, summaries = {}, []
    for s in definitions():
        clock=perf_counter()
        result=engine.evaluate(s,start,end)
        timings[s.id]=perf_counter()-clock
        (root/(s.id+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        summaries.append(dict(fixture=s.id,closed_trades=len(result['closed_trades']),
            events=[e['kind'] for t in result['closed_trades'] for e in t['exit_events']],
            invalid_entries=len(result['invalid_entries'])))
    (root/'technical-validation.json').write_text(json.dumps(dict(timing_seconds=timings, fixtures=summaries,
        purpose='Technical execution validation only; not strategy performance evidence'),indent=2),encoding='utf-8')
    print(json.dumps(dict(timing_seconds=timings,fixtures=summaries),indent=2))


if __name__=='__main__':main()
