from bisect import bisect_right
from datetime import timedelta
import polars as pl
from backend.structure.swings import confirm_swings
from backend.structure.models import StructureConfig
from ..series import SeriesCache
from ..models import Source


def features(candles):
    """No outcome bars/evidence accepted here. Every joined source closes <= timestamp."""
    cache=SeriesCache(candles); tables={}
    for tf in ('5m','15m','1h'):
        bars=cache.bars[tf]; closes=cache.closes[tf]; prefix='f_'+tf+'_'
        columns={'timestamp':list(closes),prefix+'source_close':list(closes),prefix+'close':[b.close for b in bars]}
        specs=[('rsi','RSI',None),('macd','MACD','macd'),('macd_hist','MACD','histogram'),('adx','ADX',None),
               ('atr','ATR',None),('atr_percent','ATR_PERCENT',None),('bb_width','BOLLINGER_BAND_WIDTH',None),
               ('volume','VOLUME',None),('volume_spike','VOLUME_SPIKE',None),('donchian_high','DONCHIAN','high'),('donchian_low','DONCHIAN','low')]
        for name,indicator,component in specs:
            values=list(cache.series(Source(timeframe=tf,indicator=indicator,component=component)))
            columns[prefix+name]=values
            if name in ('rsi','macd','macd_hist','adx'):
                columns[prefix+name+'_change']=[None]+[b-a if a is not None and b is not None else None for a,b in zip(values,values[1:])]
        for n in (20,50,200):
            values=list(cache.series(Source(timeframe=tf,indicator='EMA',parameters={'period':n})))
            columns[prefix+f'ema{n}']=values
            columns[prefix+f'ema{n}_distance_atr']=[(b.close-v)/a if v is not None and a else None for b,v,a in zip(bars,values,columns[prefix+'atr'])]
            columns[prefix+f'ema{n}_slope']=[None]+[b-a if a is not None and b is not None else None for a,b in zip(values,values[1:])]
        columns[prefix+'ema20_above_50']=[a>b if a is not None and b is not None else None for a,b in zip(columns[prefix+'ema20'],columns[prefix+'ema50'])]
        cfg=StructureConfig();size=cfg.pivot_left+cfg.pivot_right+1;latest={'HIGH':None,'LOW':None};previous={'HIGH':None,'LOW':None}
        for side in latest:
            for name in ('price','confirmed_at','pivot_at','higher'):columns[prefix+'swing_'+side.lower()+'_'+name]=[]
        for i,c in enumerate(bars):
            if i+1>=size:
                for swing in confirm_swings(bars[i+1-size:i+1],cfg):previous[swing.side]=latest[swing.side];latest[swing.side]=swing
            for side,s in latest.items():
                old=previous[side]
                for name,value in [('price',s.price if s else None),('confirmed_at',s.confirmation_timestamp if s else None),('pivot_at',s.pivot_timestamp if s else None),('higher',s.price>old.price if s and old else None)]:columns[prefix+'swing_'+side.lower()+'_'+name].append(value)
        tables[tf]=pl.DataFrame(columns,infer_schema_length=None).sort('timestamp')
    result=tables['5m']
    for tf in ('15m','1h'):
        result=result.join_asof(tables[tf],on='timestamp',strategy='backward',tolerance=timedelta(minutes={'15m':15,'1h':60}[tf])-timedelta(microseconds=1))
    return result
