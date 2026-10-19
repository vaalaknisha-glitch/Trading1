"""Future bars are consumed only here. Prefix o_ distinguishes every outcome."""
from dataclasses import dataclass
import numpy as np
import polars as pl


@dataclass(frozen=True)
class LabelConfig:
    horizons: tuple[int,...]=(30,60,120)
    favorable_atr: float=2.0
    adverse_atr: float=1.0

    def __post_init__(self):
        if not self.horizons or any(not isinstance(h,int) or h<=0 for h in self.horizons):raise ValueError('Positive integer minute horizons required')
        if len(set(self.horizons))!=len(self.horizons):raise ValueError('Duplicate horizon')
        if not np.isfinite(self.favorable_atr) or not np.isfinite(self.adverse_atr) or min(self.favorable_atr,self.adverse_atr)<=0:raise ValueError('Positive finite ATR thresholds required')


def outcomes(timestamps, prices, atr, minutes, config=LabelConfig()):
    times=np.asarray(timestamps,dtype=np.int64);prices=np.asarray(prices,dtype=float);atr=np.asarray(atr,dtype=float)
    mt=minutes['timestamp'].dt.epoch('s').to_numpy()+60
    if len(mt)==0 or np.any(np.diff(mt)<=0):raise ValueError('Ordered unique minute bars required')
    high=minutes['high'].to_numpy();low=minutes['low'].to_numpy();start=np.searchsorted(mt,times,side='right')
    n=len(times);valid_atr=np.isfinite(atr)&(atr>0);complete=np.ones(n,dtype=bool)
    up=np.zeros(n);down=np.zeros(n);tu=np.zeros(n,dtype=int);td=np.zeros(n,dtype=int)
    hits={key:np.full(n,-1,dtype=int) for key in ('long_favorable','long_adverse','short_favorable','short_adverse')};output={}
    def nullable(values,valid):return [float(v) if ok else None for v,ok in zip(values,valid)]
    for k in range(1,max(config.horizons)+1):
        index=start+k-1;bounded=np.minimum(index,len(mt)-1);available=(index<len(mt))&(mt[bounded]==times+k*60)
        complete &= available
        favorable=np.maximum(0,high[bounded]-prices);adverse=np.maximum(0,prices-low[bounded])
        tu=np.where(available&(favorable>up),k*60,tu);td=np.where(available&(adverse>down),k*60,td)
        up=np.where(available,np.maximum(up,favorable),up);down=np.where(available,np.maximum(down,adverse),down)
        crossed={'long_favorable':favorable>=config.favorable_atr*atr,'long_adverse':adverse>=config.adverse_atr*atr,
                 'short_favorable':adverse>=config.favorable_atr*atr,'short_adverse':favorable>=config.adverse_atr*atr}
        for key,mask in crossed.items():hits[key]=np.where((hits[key]<0)&mask&available&valid_atr,k*60,hits[key])
        if k not in config.horizons:continue
        prefix=f'o_{k}m_';output[prefix+'horizon_complete']=complete.copy().tolist()
        for side,mfe,mae,t_mfe,t_mae in [('long',up,down,tu,td),('short',down,up,td,tu)]:
            output[prefix+side+'_mfe_price']=nullable(mfe,complete);output[prefix+side+'_mae_price']=nullable(mae,complete)
            output[prefix+side+'_mfe_atr']=nullable(np.divide(mfe,atr,out=np.full(n,np.nan),where=valid_atr),complete&valid_atr)
            output[prefix+side+'_mae_atr']=nullable(np.divide(mae,atr,out=np.full(n,np.nan),where=valid_atr),complete&valid_atr)
            output[prefix+side+'_time_to_mfe_s']=nullable(t_mfe,complete);output[prefix+side+'_time_to_mae_s']=nullable(t_mae,complete)
            f,a=hits[side+'_favorable'],hits[side+'_adverse']
            output[prefix+side+'_time_to_favorable_s']=nullable(f,complete&valid_atr&(f>=0));output[prefix+side+'_time_to_adverse_s']=nullable(a,complete&valid_atr&(a>=0))
            labels=[]
            for ok,v,x,y in zip(complete,valid_atr,f,a):
                labels.append('INCOMPLETE' if not ok else 'ATR_UNAVAILABLE' if not v else 'AMBIGUOUS' if x>=0 and x==y else 'POSITIVE' if x>=0 and (y<0 or x<y) else 'NEGATIVE' if y>=0 else 'NEUTRAL')
            output[prefix+side+'_label']=labels
    return pl.DataFrame(output,infer_schema_length=None)
