"""Reproducible offline replay against locally stored LSK candles; no network or orders."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
from datetime import datetime
from collections import Counter
from backend.market.storage import ParquetCandleStore
from backend.market.models import Candle
from backend.patterns.engine import PatternEngine,calculate_batch
from backend.patterns.config import Phase5Config
from backend.scoring.engine import decide


def run():
    rows=[Candle.model_validate(r) for r in ParquetCandleStore().read('LSKUSDT','5').to_dicts()]
    # Freeze the requested stress window; later live downloads must not change this case.
    start=datetime.fromisoformat('2026-09-11T06:15:00+00:00');end=datetime.fromisoformat('2026-09-13T17:30:00+00:00')
    rows=[r for r in rows if r.confirmed and start<=r.timestamp<=end]
    if not rows:raise RuntimeError('No stored confirmed LSKUSDT 5m history')
    config=Phase5Config(max_events=10000)
    engine=PatternEngine(config);regimes=Counter();patterns=Counter();checks=Counter();samples=[];prefixes={};stages=Counter()
    checkpoints={len(rows)//2,len(rows)*3//4,len(rows)-1}
    for i,candle in enumerate(rows):
        engine.update(candle);frame=engine.history[-1]
        result=decide(frame,list(engine.active.values()),list(engine.history)[:-1],engine.config)
        regimes[frame.market.regime]+=1
        for p in engine.active.values():
            if p.pattern_type=='TREND_CONTINUATION':stages[p.stage]+=1
        if i in checkpoints:prefixes[i]=tuple(engine.events)
        rsi=frame.indicators.momentum.rsi
        recent_choch=frame.market.structure.last_choch
        recent_bearish=any(e.type=='CHOCH' and e.direction=='BEARISH' and 0<=(frame.timestamp-e.confirmation_timestamp).total_seconds()<=engine.config.pattern_window*300 for e in frame.market.structure.recent_events)
        if rsi is not None and rsi>=80 and 'BULLISH' in frame.market.structure_state and not recent_bearish:
            checks['high_rsi_intact_structure_samples']+=1
            assert (result.reversal_confirmation_score or 0)==0
        ext=frame.market.price_position.ema20.atr
        if ext is not None and abs(ext)>=engine.config.extreme_atr and frame.market.structure.bars_processed>=engine.config.min_history:
            checks['extreme_extension_samples']+=1
            assert any(g.code=='EXTREME_EXTENSION' for g in result.hard_gates)
            assert result.opportunity_state not in {'VALID_SETUP','STRONG_SETUP'}
        if frame.market.regime=='PULLBACK':
            checks['pullback_samples']+=1
            if result.reversal_stage=='REVERSAL_CONFIRMED':
                assert result.reversal_confirmation_score==100
        if frame.market.regime in {'BASE','BREAKOUT','CLIMAX','PARABOLIC','IMPULSE','PULLBACK','POST_CLIMAX'} and (not samples or samples[-1]['regime']!=frame.market.regime):
            samples.append({'timestamp':frame.timestamp.isoformat(),'close':candle.close,'regime':frame.market.regime,'rsi':rsi,'extension_atr':ext,'reversal_stage':result.reversal_stage,'opportunity':result.opportunity_state,'gates':[g.code for g in result.hard_gates]})
    batch=calculate_batch(rows,config)
    assert batch==tuple(engine.events)
    for index,expected in prefixes.items():assert calculate_batch(rows[:index+1],config)==expected
    for p in engine.events:patterns[p.pattern_type]+=1
    report={'status':'PASS','symbol':'LSKUSDT','interval':'5','candles':len(rows),'start':rows[0].timestamp.isoformat(),'end':rows[-1].timestamp.isoformat(),
        'minimum_close':min(c.close for c in rows),'maximum_close':max(c.close for c in rows),'contiguous':engine.contiguous,
        'batch_sequential_equal':True,'prefix_no_lookahead_checks':len(prefixes),'confirmed_event_count':sum(p.state=='CONFIRMED' for p in engine.events),
        'pattern_transitions':dict(patterns),'continuation_stages':dict(stages),'regimes':dict(regimes),'stress_checks':dict(checks),'phase_samples':samples,
        'limitations':['Historical public flow, book and liquidation snapshots not archived at each candle; those groups remain disabled.',
                       'Actual observed regimes are reported; the requested narrative is not forced onto historical candles.',
                       'This is causal classification replay, not a profitability backtest. Separate unit fixtures cover complete-data gates and entry geometry.']}
    Path('docs/phase5-replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='phase_samples'},indent=2))
    return report

if __name__=='__main__':run()
