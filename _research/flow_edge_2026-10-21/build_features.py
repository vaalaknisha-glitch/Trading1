# Признаки потока Bybit по минутам (монета x минута). Признак в минуту t считается только по данным с отметкой < t.
import pandas as pd,numpy as np,pyarrow.parquet as pq,glob,os
U='/mnt/user-data/uploads/Trading/TradeGuard/data/flow/';B='/home/claude/flow_edge/book/';O='/home/claude/flow_edge/out/'
days=[f'2026-10-{d}' for d in range(11,21)]
parts=[]
for d in days:
    tr=pq.read_table(U+d+'/trades_1s.parquet',columns=['symbol','timestamp','buy_usdt','sell_usdt','buy_count','sell_count','large_buy_usdt','large_sell_usdt']).to_pandas()
    tr['m']=(tr.timestamp//60000+1)*60  # конец минуты (сек): секунда ts попадает в минуту, которая закончится в m
    a=tr.groupby(['symbol','m']).agg(buy=('buy_usdt','sum'),sell=('sell_usdt','sum'),nb=('buy_count','sum'),ns=('sell_count','sum'),lb=('large_buy_usdt','sum'),ls=('large_sell_usdt','sum'))
    tk=pq.read_table(U+d+'/ticker_1s.parquet',columns=['symbol','timestamp','bid1Price','ask1Price']).to_pandas()
    tk=tk.dropna(subset=['bid1Price','ask1Price']);tk['m']=(tk.timestamp//60000+1)*60
    k=tk.sort_values('timestamp').groupby(['symbol','m']).agg(bid=('bid1Price','last'),ask=('ask1Price','last'))
    bk=pq.read_table(B+d+'.parquet',columns=['symbol','timestamp','spread_bp','imbalance_0_1','imbalance_0_5','bid_usdt_0_5','ask_usdt_0_5']).to_pandas()
    bk['m']=(bk.timestamp//60000+1)*60;bk['dep']=bk.bid_usdt_0_5+bk.ask_usdt_0_5
    b=bk.sort_values('timestamp').groupby(['symbol','m']).agg(spr=('spread_bp','mean'),ob1=('imbalance_0_1','last'),ob5=('imbalance_0_5','last'),ob1m=('imbalance_0_1','mean'),dep=('dep','mean'))
    x=k.join(a,how='left').join(b,how='left').reset_index();parts.append(x);print(d,len(x),x.symbol.nunique(),flush=True)
    del tr,tk,bk
X=pd.concat(parts).drop_duplicates(['symbol','m'],keep='last').sort_values(['symbol','m'])
out=[]
for s,g in X.groupby('symbol'):
    idx=np.arange(g.m.min(),g.m.max()+60,60);g=g.set_index('m').reindex(idx);g['symbol']=s;g.index.name='m'
    have=g.bid.notna()  # минута записана
    for c in ['buy','sell','nb','ns','lb','ls']: g[c]=g[c].where(~have,g[c].fillna(0))
    g['mid']=(g.bid+g.ask)/2;g['vol']=g.buy+g.sell;g['net']=g.buy-g.sell;g['n']=g.nb+g.ns
    f=pd.DataFrame(index=g.index);f['symbol']=s;f['mid']=g.mid;f['spr']=g.spr
    for w in [1,5,15,60]:
        nv=g.net.rolling(w,min_periods=w).sum();vv=g.vol.rolling(w,min_periods=w).sum()
        f[f'imb{w}']=nv/vv.replace(0,np.nan)
    v24=g.vol.rolling(1440,min_periods=360).mean();n24=g.n.rolling(1440,min_periods=360).mean()
    f['cnt_int5']=np.log((g.n.rolling(5,min_periods=5).mean()+1)/(n24+1))
    f['vol_int5']=np.log((g.vol.rolling(5,min_periods=5).mean()+1)/(v24+1))
    f['net15_v24']=g.net.rolling(15,min_periods=15).sum()/(15*v24)   # чистый поток относительно обычного объёма
    L=(g.lb+g.ls).rolling(15,min_periods=15).sum();V15=g.vol.rolling(15,min_periods=15).sum().replace(0,np.nan)
    f['large_share15']=L/V15;f['large_imb15']=(g.lb-g.ls).rolling(15,min_periods=15).sum()/V15
    f['ob1']=g.ob1;f['ob5']=g.ob5;f['ob1m']=g.ob1m
    f['dep_chg5']=np.log(g.dep/g.dep.shift(5))
    lm=np.log(g.mid)
    for w in [5,15,60]: f[f'ret{w}']=(lm-lm.shift(w))*1e4
    # цена за единицу потока: доходность 15 мин (б.п.) на чистый поток, нормированный обычным объёмом
    f['impact15']=f.ret15/(f.net15_v24.abs()*100+1)*np.sign(f.net15_v24)
    f['div15']=f.imb15-np.tanh(f.ret15/50)  # поток против цены
    for h in [5,15,30,60]: f[f'fwd{h}']=(lm.shift(-h)-lm)*1e4
    f['fwd60_d1']=(lm.shift(-61)-lm.shift(-1))*1e4   # вход через 1 минуту
    out.append(f.reset_index())
F=pd.concat(out,ignore_index=True)
F=F[F.mid.notna()]
F['day']=pd.to_datetime(F.m,unit='s').dt.strftime('%m-%d')
F.to_parquet(O+'features_1m.parquet');print(F.shape,F.symbol.nunique());print(F.describe().T.round(3).to_string())
