"""Hypothetical LSK position; uses only evidence knowable at each close."""
import sys,json
from pathlib import Path
from datetime import datetime,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.market.models import Candle
from backend.market.storage import ParquetCandleStore
from backend.patterns.engine import PatternEngine
from backend.risk.models import Phase6Config
from backend.risk.position_size import calculate
from backend.journal.models import TradePlan
from backend.position.models import PositionState
from backend.position.manager import observe
from backend.position.exit_engine import evaluate

def run():
    start=datetime.fromisoformat('2026-09-11T06:15:00+00:00');end=datetime.fromisoformat('2026-09-13T17:30:00+00:00')
    rows=[Candle.model_validate(r) for r in ParquetCandleStore().read('LSKUSDT','5').to_dicts()]
    rows=[r for r in rows if r.confirmed and start<=r.timestamp<=end]
    engine=PatternEngine();config=Phase6Config();position=plan=None;samples=[];high_rsi=[]
    for candle in rows:
        engine.update(candle);frame=engine.history[-1]
        if position is None:
            # First bullish closed breakout after the fixed 200-bar warm-up; no hindsight top selection.
            bullish=[e for e in frame.market.structure.recent_events if e.direction=='BULLISH' and e.type in {'BOS','RANGE_BREAK'} and e.confirmation_timestamp==frame.timestamp]
            if frame.market.structure.bars_processed<200 or not bullish:continue
            stop=min(c.low for c in list(engine.structure.candles)[-10:]);entry=candle.close
            if stop>=entry:continue
            sizing=calculate(2000,entry,stop,.5,entry+3*(entry-stop),'LONG')
            plan=TradePlan(symbol='LSKUSDT',direction='LONG',interval='5',planned_entry=entry,stop_loss=stop,target_1=entry+3*(entry-stop),thesis='First known bullish breakout after warm-up holds',invalidation_level=stop,created_at=frame.timestamp)
            position=PositionState(id='hypothetical-lsk',symbol='LSKUSDT',direction='LONG',interval='5',entry_price=entry,stop_price=stop,initial_stop=stop,targets=(plan.target_1,),quantity=sizing.quantity,initial_quantity=sizing.quantity,initial_risk_R=sizing.risk_amount,highest_price_since_entry=entry,lowest_price_since_entry=entry,opened_at=frame.timestamp,trade_plan_id=plan.id)
            entry_data={'timestamp':frame.timestamp.isoformat(),'entry':entry,'stop':stop,'quantity':sizing.quantity,'risk_usdt':sizing.risk_amount}
            continue
        # Entry at prior close: this subsequent candle's range is now knowable.
        position=observe(position,candle.close,frame.timestamp,high=candle.high,low=candle.low)
        result=evaluate(position,plan,frame,config,frame.timestamp,full_exit=True)
        rsi=frame.indicators.momentum.rsi
        if rsi is not None and rsi>=80 and result.thesis_state=='THESIS_VALID' and result.groups['STRUCTURE']==0:
            assert result.exit_state not in {'THESIS_BROKEN','EXIT_CONFIRMATION'}
            high_rsi.append({'timestamp':frame.timestamp.isoformat(),'rsi':rsi,'current_r':position.current_R,'exit_state':result.exit_state,'exit_score':result.exit_score})
        if not samples or samples[-1]['exit_state']!=result.exit_state:
            samples.append({'timestamp':frame.timestamp.isoformat(),'price':candle.close,'current_r':position.current_R,'mfe_r':position.MFE,'mae_r':position.MAE,'exit_state':result.exit_state,'thesis_state':result.thesis_state,'exit_score':result.exit_score,'coverage':result.evidence_coverage})
    assert position is not None and high_rsi
    report={'status':'PASS','symbol':'LSKUSDT','interval':'5','candles':len(rows),'hypothetical':True,'entry_rule':'First confirmed bullish BOS/RANGE_BREAK after 200-bar warm-up; entry at close, stop at prior 10-bar low. Fixed 2000 USDT reference, 0.5% risk.','entry':entry_data,'mfe_r':position.MFE,'mae_r':position.MAE,'mfe_price':position.highest_price_since_entry,'ending_r_if_held':position.current_R,'high_rsi_intact_cases':len(high_rsi),'high_rsi_samples':high_rsi,'state_transitions':samples,'limitations':['No historical flow, book or derivatives are supplied.','Position remains hypothetically open for excursion observation even after thesis fails; this is not an executed strategy return.','MFE uses later observed candle extremes, not a claim the top was knowable.','Bar data cannot determine intrabar order of touches; no stop/target executions are simulated.','No fees, funding, spread, lot rounding or slippage.']}
    Path('docs/phase6-replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'high_rsi_samples','state_transitions'}},indent=2))
    return report

if __name__=='__main__':run()
