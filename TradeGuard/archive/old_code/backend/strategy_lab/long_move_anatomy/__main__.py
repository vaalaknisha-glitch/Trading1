import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import polars as pl
from ..adaptive.data import History
from ..opportunity_analysis.analysis import univariate
from .core import Config,outcomes,episode_anchors

ROOT=Path('data/opportunity_miner/long_move_anatomy')
SOURCE=Path('data/opportunity_miner/10a/dataset.parquet')
MATCH=['f_5m_rsi','f_5m_rsi_change','f_5m_macd_hist_change','f_5m_volume_spike','f_5m_atr_percent','f_15m_adx','f_1h_ema20_above_50']
DISPLAY=['f_5m_rsi','f_5m_rsi_change','f_5m_macd_hist','f_5m_macd_hist_change','f_5m_adx','f_5m_adx_change','f_5m_atr_percent','f_5m_volume_spike',
         'f_5m_ema20_distance_atr','f_15m_ema20_above_50','f_1h_ema20_above_50','f_5m_swing_low_higher','f_oi_change_5m','f_delta_5m','f_cvd_utc_day']


def iso(t):return datetime.fromtimestamp(int(t),timezone.utc).isoformat()


def write(name,obj):
    (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gain-percent',type=float,default=10);parser.add_argument('--hours',type=int,default=24);args=parser.parse_args()
    config=Config(args.gain_percent,args.hours);started=time.perf_counter();ROOT.mkdir(parents=True,exist_ok=True)
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest();raw=pl.read_parquet(SOURCE)
    feature_names=[c for c in raw.columns if c.startswith('f_')];frame=raw.select(['timestamp']+feature_names)
    times=frame['timestamp'].dt.epoch('s').to_numpy();prices=frame['f_5m_close'].to_numpy();history=History();minute=history.frames['1m']
    mt=minute['timestamp'].dt.epoch('s').to_numpy()+60;high=minute['high'].to_numpy();low=minute['low'].to_numpy()
    labels=outcomes(times,prices,mt,high,low,config);output=frame.hstack(pl.DataFrame(labels,infer_schema_length=None))
    output.write_parquet(ROOT/'all_points.parquet',compression='zstd')
    anchors=episode_anchors(labels,prices);features=frame.to_dicts();episodes=[];trajectories=[]
    cut=times[int(.8*len(times))];discovery=times+config.horizon_hours*3600<cut;validation=times>=cut
    matrix=np.column_stack([frame[c].cast(pl.Float64).to_numpy() for c in MATCH]);median=np.nanmedian(matrix[discovery],axis=0)
    q25,q75=np.nanquantile(matrix[discovery],[.25,.75],axis=0);scale=np.where(q75>q25,q75-q25,1);normal=(matrix-median)/scale
    valid=np.isfinite(normal).all(axis=1);negative=np.array([r['o_status']=='NOT_REACHED' for r in labels])
    def trajectory(index,episode,kind):
        rows=[]
        for minutes in (1440,720,240,60,15,0):
            stamp=times[index]-minutes*60;j=np.searchsorted(times,stamp)
            row={k:None for k in DISPLAY}
            if j<len(times) and times[j]==stamp:row.update({k:features[j][k] for k in DISPLAY})
            rows.append(dict(episode=episode,kind=kind,minutes_before=minutes,timestamp=iso(stamp),**row))
        trajectories.extend(rows);return rows
    for e,a in enumerate(anchors):
        i=a['anchor'];r=labels[i];hit=r['o_hit_index'];peak=r['o_peak_index'];control=None
        options=np.flatnonzero(negative&valid&(np.abs(times-times[i])<=30*86400)&((times<cut)==(times[i]<cut)))
        if valid[i] and len(options):
            distances=np.mean((normal[options]-normal[i])**2,axis=1);j=int(options[np.argmin(distances)])
            control=dict(index=j,timestamp=iso(times[j]),price=float(prices[j]),distance=float(np.sqrt(distances.min())),mfe_percent=labels[j]['o_mfe_percent'],mae_percent=labels[j]['o_mae_percent'],trajectory=trajectory(j,e,'CONTROL'))
        episodes.append(dict(id=e,index=i,timestamp=iso(times[i]),price=float(prices[i]),
            entry_window_start=iso(times[a['first']]),entry_window_end=iso(times[a['last']]),entry_window_rows=a['last']-a['first']+1,
            first_hit_at=iso(mt[hit]),hit_hours=r['o_hit_hours'],target_price=float(prices[i]*(1+config.price_gain_percent/100)),
            future_peak_at=iso(mt[peak]),future_peak_price=float(high[peak]),mfe_percent=r['o_mfe_percent'],mae_percent=r['o_mae_percent'],
            mae_before_hit_percent=r['o_mae_before_hit_percent'],trajectory=trajectory(i,e,'RALLY'),control=control))
    write('episodes.json',episodes);pl.DataFrame(trajectories,infer_schema_length=None).write_parquet(ROOT/'trajectories.parquet',compression='zstd')
    reached=np.array([r['o_status']=='REACHED' for r in labels]);eligible=reached|negative;y=reached.astype(float);stats=[]
    numeric=[n for n in feature_names if frame.schema[n].is_numeric() or frame.schema[n]==pl.Boolean]
    for name in numeric:
        x=frame[name].cast(pl.Float64).to_numpy();d=univariate(x,y,discovery&eligible);v=univariate(x,y,validation&eligible)
        stats.append(dict(feature=name,discovery=d,validation=v))
    write('feature_comparison.json',stats)
    counts={s:sum(r['o_status']==s for r in labels) for s in ('REACHED','NOT_REACHED','INCOMPLETE')}
    metadata=dict(config=asdict(config),range=[iso(times[0]),iso(times[-1])],rows=len(times),counts=counts,entry_windows=len(episodes),
        discovery_end=iso(times[discovery][-1]),validation_start=iso(cut),purge_hours=config.horizon_hours,
        baseline_discovery=float(y[eligible&discovery].mean()),baseline_validation=float(y[eligible&validation].mean()),
        feature_columns=feature_names,source_hash=source_hash,history_hashes=history.hashes,
        definitions=dict(entry='Closed 5m close, not hindsight candle low',target='Future 1m high reaches +price_gain_percent within horizon; no stop assumption',
            episodes='Contiguous successful-entry windows; representative is minimum close within that window, chosen retrospectively. Windows can share future rallies and are not independent trades.',
            drawdown='Maximum adverse excursion from entry close; before-hit value includes the whole hit minute conservatively',
            controls='Nearest finite normalized feature vector among NOT_REACHED points within +/-30d and same chronological split; discovery-only median/IQR; repeated controls allowed',
            cutoff='All f_ features already point-in-time in 10A; future information only labels/retrospective grouping; 24h pre-boundary purge for feature comparisons'),
        match_features=MATCH,match_discovery_median=median.tolist(),match_discovery_iqr_scale=scale.tolist(),runtime_seconds=time.perf_counter()-started)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    write('metadata.json',metadata)
    # A standalone offline viewer; no connection to live backend or exchange.
    bars=history.frames['5m'];close_times=bars['timestamp'].dt.epoch('s').to_numpy()+300
    chart=[[int(t),float(o),float(h),float(l),float(c)] for t,o,h,l,c in zip(close_times,bars['open'],bars['high'],bars['low'],bars['close'])]
    payload=json.dumps(dict(metadata=metadata,episodes=episodes,bars=chart,display=DISPLAY),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    template=Path(__file__).with_name('viewer.html').read_text(encoding='utf-8');(ROOT/'viewer.html').write_text(template.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf-8')
    print(json.dumps({k:metadata[k] for k in ['range','rows','counts','entry_windows','baseline_discovery','baseline_validation','runtime_seconds']}),flush=True)


if __name__=='__main__':main()
