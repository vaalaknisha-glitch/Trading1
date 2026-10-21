import numpy as np,pandas as pd,os
C=os.path.expanduser('~/mnt/Trading/TradeGuard/data/multi_market/candles/')
BIG={'BTCUSDT','ETHUSDT','SOLUSDT','BNBUSDT','XRPUSDT','DOGEUSDT'}
SLIP=0.0002
STOP_SLIP_ATR=float(os.environ.get('STOP_SLIP_ATR','0.12'))  # средн. проскальзывание фактических стопов PAPER за уровнем стопа, в ATR
_cache={}
def bars(s):
    if s not in _cache: _cache[s]=np.load(C+s+'.npy')[:,:5]
    return _cache[s]
def tick(s):
    m=bars(s);p=np.unique(m[-3000:,1:5].ravel());d=np.diff(p);d=d[d>p[0]*1e-7]
    return float(np.min(d)) if len(d) else float(p[0]*1e-4)
def walk(m,d,i0,t_end,stop,tg,atr,raw,best=None,trail=None,be_at=None,def_trail_from=None,strict=0.0,stop_only_first=False,slip=None):
    """Свечи 1m с индекса i0 до t_end. Внутри свечи сначала стоп (консервативно), потом цель.
    Перенос стопа (трейл / безубыток) применяется со следующей свечи. strict: цель исполняется только при проходе цены на strict дальше."""
    best=raw if best is None else best;n=len(m);i=i0;first=True
    while i<n and m[i,0]<t_end:
        t0,o,h,l,c=m[i];adv,fav=(l,h) if d==1 else (h,l)
        if d*(adv-stop)<=0: return (o if d*(o-stop)<=0 else stop)-d*(STOP_SLIP_ATR if slip is None else slip)*atr,'STOP',t0+60
        if tg is not None and not (stop_only_first and first) and d*(fav-(tg+d*strict))>=0: return (o if d*(o-tg)>=0 else tg),'TARGET',t0+60
        best=max(best,fav) if d==1 else min(best,fav)
        if trail is not None:
            cand=best-d*trail*atr;stop=max(stop,cand) if d==1 else min(stop,cand)
        elif def_trail_from is not None and d*(best-def_trail_from[0])>=def_trail_from[1]:
            cand=best-d*2*atr;stop=max(stop,cand) if d==1 else min(stop,cand)
        if be_at is not None and d*(fav-be_at)>=0:
            stop=max(stop,raw) if d==1 else min(stop,raw)
        i+=1;first=False
    if i==i0: return None,'NODATA',None
    return m[i-1,4],'TIME',m[i-1,0]+60
def Rv(raw,ex,d,atr,c,cin=None,cout=None):
    cin=c if cin is None else cin;cout=c if cout is None else cout
    return (d*(ex-raw)-cin*raw-cout*ex)/(2*atr+2*raw*c)
def stats(r,df,col):
    x=df[col].astype(float);n=len(x);mid=df.opened.min()+(df.opened.max()-df.opened.min())/2
    bysym=x.groupby(df.symbol).sum().sort_values(ascending=False)
    return dict(variant=r,n=n,total_R=x.sum(),R_per_trade=x.mean(),half1=x[df.opened<mid].sum(),half2=x[df.opened>=mid].sum(),
        no_top3_coins=x[~df.symbol.isin(bysym.index[:3])].sum(),no_best5=x.sum()-x.nlargest(5).sum(),t=x.mean()/x.std()*np.sqrt(n))
