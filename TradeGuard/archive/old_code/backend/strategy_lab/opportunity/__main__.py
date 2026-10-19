import argparse
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import hashlib
import io
import json
from pathlib import Path
import time
import polars as pl
from backend.market.models import Candle
from ..adaptive.data import History
from .features import features
from .outcomes import outcomes,LabelConfig
from .evidence import Evidence

ROOT=Path('data/opportunity_miner/10a')


def build(history,evidence,config,start=None,end=None):
    candles={}
    for tf in ('5m','15m','1h'):
        frame=history.frames[tf]
        if start is not None:frame=frame.filter(pl.col('timestamp')>=start-timedelta(days=15))
        if end is not None:frame=frame.filter(pl.col('timestamp')<end)
        candles[tf]=[Candle.model_validate(r) for r in frame.iter_rows(named=True)]
    frame=features(candles)
    if start is not None:frame=frame.filter(pl.col('timestamp')>=start)
    if end is not None:frame=frame.filter(pl.col('timestamp')<end)
    times=frame['timestamp'].to_list();frame=frame.hstack(evidence.frame(times))
    numeric=[c for c,d in frame.schema.items() if c.startswith('f_') and d.is_numeric()]
    frame=frame.with_columns(pl.sum_horizontal([pl.col(c).is_null().cast(pl.Int32) for c in numeric]).alias('q_missing_numeric_features'),
        pl.lit('CLOSED').alias('q_candle'),pl.lit('ADAUSDT').alias('symbol'))
    labels=outcomes(frame['timestamp'].dt.epoch('s').to_numpy(),frame['f_5m_close'].to_numpy(),frame['f_5m_atr'].to_numpy(),history.frames['1m'],config)
    return frame.hstack(labels)


def validate(frame):
    assert frame['timestamp'].n_unique()==frame.height and frame['timestamp'].is_sorted()
    for col in frame.columns:
        if col.endswith('source_close') or col.endswith('confirmed_at') or col=='f_cvd_session_start':
            assert frame.filter(pl.col(col)>pl.col('timestamp')).height==0,col
        if frame.schema[col].is_float():assert not frame[col].is_nan().any() and not frame[col].is_infinite().any(),col
    return dict(unique_chronological=True,source_closes_not_future=True,swings_confirmed_before_use=True,no_nan_or_infinity=True)


def metadata(frame,config,history,evidence,seconds):
    return dict(symbol='ADAUSDT',timestamp_semantics='5m candle CLOSE; entry reference = that close',
        first_timestamp=frame['timestamp'].min().isoformat(),last_timestamp=frame['timestamp'].max().isoformat(),rows=frame.height,
        label_config=asdict(config),feature_columns=[c for c in frame.columns if c.startswith('f_')],outcome_columns=[c for c in frame.columns if c.startswith('o_')],
        quality_columns=[c for c in frame.columns if c.startswith('q_')],
        feature_definitions=dict(indicators='Existing SeriesCache defaults: RSI14, MACD12/26/9, ADX14, ATR14, BB20/2, volume ratio SMA20, Donchian20; EMA20/50/200',
            changes='Difference from previous CLOSED source-timeframe bar; EMA slope in price units/bar; distance normalized by source-timeframe ATR',
            structure='Existing confirmed strict swing pivots, left=3/right=3; higher compares the latest two confirmed same-side pivots; not a reconstructed live BOS/CHOCH engine',
            htf='Backward as-of join on source CLOSE, no stale forward fill after end of source; current closed Donchian includes current closed candle',
            oi='Exact scheduled event timestamp only; no carry across missing scheduled samples',
            cvd='UTC-day cumulative archived trade delta, reset at midnight; no live-session CVD equivalence',
            evidence_availability='Exchange event times / completed minute boundaries; historical network arrival times not recorded'),
        outcome_definitions=dict(labels='POSITIVE=favorable barrier first, NEGATIVE=adverse first, NEUTRAL=neither by horizon, AMBIGUOUS=both first hit within same 1m OHLC bar; incomplete horizons and unavailable ATR are explicit states',
            time='Seconds to END of first hitting 1m bar, upper bound with 60s resolution; extrema time uses first occurrence, zero if no excursion',
            mfe_mae='Nonnegative extrema relative to snapshot close, price and snapshot-ATR units; LONG and SHORT mirrored; future bars strictly after timestamp',
            incomplete='Any missing minute or unfinished horizon invalidates full-horizon outcomes; no rows dropped'),
        label_counts={c:dict(frame.group_by(c).len().iter_rows()) for c in frame.columns if c.endswith('_label')},
        coverage={c:dict(present=frame.height-frame[c].null_count(),missing=frame[c].null_count(),percent=100*(frame.height-frame[c].null_count())/frame.height) for c in frame.columns if c.startswith('f_')},
        source_hashes=history.hashes|evidence.hashes,code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
        runtime_seconds=seconds,checks=validate(frame),limitations=['No actual fill, fees, spread, funding cashflows or tradability assertion','1m intrabar order unknowable; ambiguous labels retained','Overlapping labels are dependent; no ML or strategy/filter selection','Initial indicator warmup stays null; early period lacks 1m outcomes','Orderbook/liquidations absent; public OI/trades only where cached; settlement funding not treated as predicted funding'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['small','full'],default='small')
    parser.add_argument('--favorable-atr',type=float,default=2);parser.add_argument('--adverse-atr',type=float,default=1)
    parser.add_argument('--horizons',type=int,nargs='+',default=[30,60,120]);args=parser.parse_args()
    config=LabelConfig(tuple(args.horizons),args.favorable_atr,args.adverse_atr)
    if args.mode=='full':
        pilot=json.loads((ROOT/'small'/'metadata.json').read_text());assert pilot['deterministic_check'] and pilot['label_config']==json.loads(json.dumps(asdict(config)))
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pilot['code_hashes'].items())
    started=time.perf_counter();history=History();evidence=Evidence()
    start=datetime(2026,5,26,tzinfo=timezone.utc) if args.mode=='small' else None
    end=start+timedelta(days=1) if start else None
    frame=build(history,evidence,config,start,end);root=ROOT/'small' if args.mode=='small' else ROOT;root.mkdir(parents=True,exist_ok=True)
    path=root/'dataset.parquet';tmp=path.with_suffix('.tmp');frame.write_parquet(tmp,compression='zstd');tmp.replace(path)
    result=metadata(frame,config,history,evidence,time.perf_counter()-started)
    if args.mode=='small':
        second=build(history,evidence,config,start,end);assert frame.equals(second)
        buffer=io.BytesIO();second.write_parquet(buffer,compression='zstd')
        assert hashlib.sha256(buffer.getvalue()).digest()==hashlib.sha256(path.read_bytes()).digest()
        result['deterministic_check']=True
    result['dataset_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();result['dataset_bytes']=path.stat().st_size
    result['runtime_seconds']=time.perf_counter()-started
    (root/'metadata.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('first_timestamp','last_timestamp','rows','label_counts','runtime_seconds','dataset_bytes')}),flush=True)


if __name__=='__main__':main()
