"""Reuse the existing causal feature/structure engines at CLOSED 5-minute boundaries."""
import numpy as np
from backend.ada_bot.evolution.features import build
from backend.ada_bot.volume_learning import aggregate
from backend.market.models import Candle
from backend.patterns.engine import PatternEngine
from backend.indicators.engine import IndicatorEngine

def analyze(symbol,minutes):
    aligned=minutes[np.flatnonzero(minutes[:,0]%3600==0)[0]:]
    if len(aligned)<1440:raise ValueError('INITIALIZING: less than one contiguous day')
    times,x,names,closes=build(aligned)
    frames={};patterns=[];structure=None
    for size in (1,5,15,60,240):
        start=np.flatnonzero(aligned[:,0]%(size*60)==0)
        if not len(start):continue
        rows=aggregate(aligned[start[0]:],size).tail(450)
        engine=PatternEngine() if size==5 else IndicatorEngine()
        for row in rows.iter_rows(named=True):
            candle=Candle(symbol=symbol,interval=str(size),timestamp=int(row['time']-size*60)*1000,
                open=row['open'],high=row['high'],low=row['low'],close=row['close'],volume=row['volume'],confirmed=True)
            engine.update(candle)
        indicator=engine.structure.indicators.snapshots[-1] if size==5 else engine.snapshots[-1]
        frames[str(size)]=indicator.model_dump(mode='json')
        if size==5:
            structure=engine.structure.snapshot().model_dump(mode='json')
            patterns=[p.model_dump(mode='json') for p in engine.active.values()]
    chart=aggregate(aligned,5).tail(180).to_dicts()
    return dict(symbol=symbol,t=float(times[-1]),price=float(closes[-1]),features=dict(zip(names,x[-1].tolist())),
        atr=float(x[-1,names.index('f_5m_atr_fraction')]*closes[-1]),frames=frames,structure=structure,patterns=patterns,chart=chart,
        feature_missing=int(np.isnan(x[-1]).sum()),feature_count=len(names))
