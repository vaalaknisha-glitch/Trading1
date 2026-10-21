# Задача B, проверка по записи потока (Bybit, 1 с): исполнилась бы лимитная заявка по лучшей цене стороны
import pandas as pd,numpy as np,glob,sys
F='/mnt/user-data/uploads/Trading/TradeGuard/data/flow/'
t=pd.read_csv(sys.argv[1])
tk=pd.concat([pd.read_parquet(f,columns=['symbol','timestamp','bid1Price','ask1Price']) for f in sorted(glob.glob(F+'*/ticker_1s.parquet'))])
tr=pd.concat([pd.read_parquet(f,columns=['symbol','timestamp','high','low','quality']) for f in sorted(glob.glob(F+'*/trades_1s.parquet'))])
syms=set(tk.symbol)&set(t.symbol);t=t[t.symbol.isin(syms)]
tk=tk[tk.symbol.isin(syms)].sort_values(['symbol','timestamp']);tr=tr[tr.symbol.isin(syms)].sort_values(['symbol','timestamp'])
print('ticker range',pd.to_datetime(tk.timestamp.min(),unit='ms'),pd.to_datetime(tk.timestamp.max(),unit='ms'),'quality',tr.quality.value_counts().to_dict())
out=[]
for s,g in t.groupby('symbol'):
    K=tk[tk.symbol==s];X=tr[tr.symbol==s]
    kt=K.timestamp.values;xt=X.timestamp.values;xh=X.high.values;xl=X.low.values
    pr=np.unique(np.r_[K.bid1Price.dropna().values[-5000:],K.ask1Price.dropna().values[-5000:]]);dd=np.diff(pr);tick=dd[dd>pr[0]*1e-7].min()
    for _,r in g.iterrows():
        ms=r.opened*1000;i=np.searchsorted(kt,ms,side='right')-1
        if i<0 or ms-kt[i]>5000: out.append(dict(id=r.id,bybit_ok=False));continue
        bid,ask=K.bid1Price.values[i],K.ask1Price.values[i];d=1 if r.side=='LONG' else -1
        L=bid if d==1 else ask
        o=dict(id=r.id,bybit_ok=True,bybit_spread_bps=(ask-bid)/bid*1e4,bybit_tick=tick,bybit_spread_ticks=round((ask-bid)/tick))
        j0=np.searchsorted(xt,ms,side='right')  # секунды строго после сигнала
        for N in [60,120,300]:
            j1=np.searchsorted(xt,ms+N*1000,side='right')
            if d==1: lo=xl[j0:j1];touch=np.any(lo<=L+1e-12);strict=np.any(lo<=L-tick+1e-12)
            else: hi=xh[j0:j1];touch=np.any(hi>=L-1e-12);strict=np.any(hi>=L+tick-1e-12)
            o[f'bb_touch_{N}']=bool(touch);o[f'bb_strict_{N}']=bool(strict)
        # секунда до сигнала: был ли разрыв в записи
        o['bb_trades_in_5m']=int(j1-j0)
        out.append(o)
O=pd.DataFrame(out);O.to_csv('flow_fill.csv.gz',index=False);print(len(O),O.bybit_ok.sum());print(O.drop(columns='id').describe().T.round(3))
