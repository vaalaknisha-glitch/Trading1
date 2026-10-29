import pandas as pd,numpy as np,os
C=os.path.expanduser('~/mnt/Trading/TradeGuard/data/multi_market/candles/')
BIG={'BTCUSDT','ETHUSDT','SOLUSDT','BNBUSDT','XRPUSDT','DOGEUSDT'}
t=pd.read_csv('trades_prepped.csv.gz')
cache={}
def bars(s):
    if s not in cache: cache[s]=np.load(C+s+'.npy')
    return cache[s]
def run(r,k,tgt_mult,start_offset=0):
    """static bracket from entry; returns (exit_raw, reason, minutes, raw_entry)"""
    m=bars(r.symbol);d=r.d
    raw=r.entry/(1+d*0.0002)
    stop=raw-d*k*r.atr;tg=raw+d*tgt_mult*r.atr
    end=r.opened+6*3600
    # first full minute after entry
    i0=np.searchsorted(m[:,0],np.ceil(r.opened/60)*60)
    seg=m[i0:np.searchsorted(m[:,0],end)]
    for t0,o,h,l,c,*_ in seg:
        adv,fav=(l,h) if d==1 else (h,l)
        if d*(adv-stop)<=0: return (o if d*(o-stop)<=0 else stop),'STOP',(t0+60-r.opened)/60,raw
        if d*(fav-tg)>=0: return (o if d*(o-tg)>=0 else tg),'TARGET',(t0+60-r.opened)/60,raw
    if len(seg)==0: return raw,'NODATA',0,raw
    return seg[-1,4],'TIME',(seg[-1,0]+60-r.opened)/60,raw
def R(raw,ex,d,k,atr,c): return (d*(ex-raw)-c*(raw+ex))/(k*atr+2*raw*c)
rows=[]
for _,r in t.iterrows():
    out=dict(id=r.id)
    cbig=0.0007 if r.symbol in BIG else 0.0012
    for k,tm,name in [(2,4,'k2_t2R'),(3,6,'k3_t2R'),(4,8,'k4_t2R'),(3,4,'k3_tOrig'),(4,4,'k4_tOrig'),(2,1e9,'k2_noT'),(3,1e9,'k3_noT'),(4,1e9,'k4_noT')]:
        ex,why,mins,raw=run(r,k,tm)
        out[name+'_why']=why;out[name+'_min']=mins
        out[name+'_R07']=R(raw,ex,r.d,k,r.atr,0.0007);out[name+'_Rbig']=R(raw,ex,r.d,k,r.atr,cbig)
    # after-stop: did price reach original target within 6h of open, after the actual close
    m=bars(r.symbol);raw=r.entry/(1+r.d*0.0002);tg=raw+r.d*4*r.atr
    seg=m[np.searchsorted(m[:,0],np.floor(r.closed/60)*60):np.searchsorted(m[:,0],r.opened+6*3600)]
    if len(seg):
        fav=seg[:,2] if r.d==1 else seg[:,3]
        out['post_reach_target']=bool(np.any(r.d*(fav-tg)>=0))
        out['post_max_fav_R']=float(np.max(r.d*(fav-raw))/(2*r.atr))
        out['post_close_6h_R']=float(r.d*(seg[-1,4]-raw)/(2*r.atr))
    rows.append(out)
S=pd.DataFrame(rows);S.to_csv('sim_brackets.csv.gz',index=False);print('done',len(S))
