# Тест B: признаки потока в момент входа сделок сканера (PAPER с 12.10) — отделяют ли прибыльные от убыточных
import pandas as pd,numpy as np
O='/home/claude/flow_edge/out/'
F=pd.read_parquet(O+'features_1m.parquet')
t=pd.read_csv('/mnt/user-data/uploads/Trading/_research/scanner_exit_limit_2026-10-21/trades.csv.gz')
t['d']=np.where(t.side=='LONG',1,-1);t['dist']=(t.entry-t.initial_stop).abs()
t['R']=t.pnl/(t.qty*(t.dist+2*t.entry*0.0007))
t['mins']=(t.closed-t.opened)/60
t['hard_stop']=(t.reason=='STOP')&((t.stop-t.initial_stop).abs()<=t.initial_stop.abs()*1e-6)
t['fast_stop']=t.hard_stop&(t.mins<=60)
t['m']=(t.opened//60)*60   # последняя полностью закончившаяся минута до входа
FEAT=['imb1','imb5','imb15','imb60','cnt_int5','vol_int5','net15_v24','large_share15','large_imb15','ob1','ob5','ob1m','dep_chg5','spr','impact15','div15','ret5','ret15','ret60']
SIGNED=['imb1','imb5','imb15','imb60','net15_v24','large_imb15','ob1','ob5','ob1m','impact15','div15','ret5','ret15','ret60']
print('сделок всего',len(t),'монет',t.symbol.nunique(),'есть в записи потока:',t.symbol.isin(set(F.symbol)).sum())
print('сделки сканера не на Bybit-записи:',sorted(set(t.symbol)-set(F.symbol))[:40])
T=t.merge(F[['symbol','m']+FEAT],on=['symbol','m'],how='inner')
for c in SIGNED: T['al_'+c]=T.d*T[c]   # >0 = поток/стакан «за» сторону сделки
T=T[T.opened<1792540800]  # до конца 20.10 (полные дни потока)
T['half']=np.where(T.opened<T.opened.median(),'1-я половина','2-я половина')
print('сопоставлено',len(T),'монет',T.symbol.nunique(),'средн. R',T.R.mean().round(3),'быстрых стопов',T.fast_stop.mean().round(3))
top3=T.groupby('symbol').R.sum().sort_values(ascending=False).head(3).index.tolist();print('топ-3 монеты по сумме R:',top3)
X=[('al_'+c) for c in SIGNED]+['cnt_int5','vol_int5','large_share15','dep_chg5','spr']
def tstat(x): x=np.asarray(x,float);x=x[~np.isnan(x)];return x.mean()/x.std(ddof=1)*np.sqrt(len(x)) if len(x)>2 else np.nan
rows=[]
for f in X:
    g=T.dropna(subset=[f])
    if len(g)<50: continue
    q=pd.qcut(g[f].rank(method='first'),3,labels=['низ','сред','верх'])
    lo=g[q=='низ'];hi=g[q=='верх']
    o=dict(feature=f,n=len(g),R_low=lo.R.mean(),R_mid=g[q=='сред'].R.mean(),R_high=hi.R.mean(),diff_hi_lo=hi.R.mean()-lo.R.mean())
    # t-критерий разницы (Уэлч)
    o['t_diff']=(hi.R.mean()-lo.R.mean())/np.sqrt(hi.R.var()/len(hi)+lo.R.var()/len(lo))
    o['spearman_R']=g[[f,'R']].corr('spearman').iloc[0,1]
    for hn,hh in g.groupby('half'):
        o['rho_'+hn[:1]]=hh[[f,'R']].corr('spearman').iloc[0,1]
    nt=g[~g.symbol.isin(top3)];o['rho_no_top3']=nt[[f,'R']].corr('spearman').iloc[0,1]
    o['fast_low']=lo.fast_stop.mean();o['fast_high']=hi.fast_stop.mean()
    o['rho_fast']=g[[f]].assign(y=g.fast_stop.astype(float)).corr('spearman').iloc[0,1]
    o['stable']=np.sign(o['rho_1'])==np.sign(o['rho_2'])==np.sign(o['rho_no_top3'])
    rows.append(o)
Q=pd.DataFrame(rows).sort_values('t_diff',key=abs,ascending=False);Q.to_csv(O+'testB_quantiles.csv.gz',index=False)
pd.set_option('display.width',260);print(Q.round(3).to_string())
# Фильтр: выбор признака и порога на 1-й половине, проверка на 2-й
A=T[T.half=='1-я половина'];Bh=T[T.half=='2-я половина']
best=None
for f in X:
    for qq in [0.33,0.5]:
        for keep in ['high','low']:
            thr=A[f].quantile(qq if keep=='high' else 1-qq)
            k=A[f]>=thr if keep=='high' else A[f]<=thr
            if k.sum()<30: continue
            gain=A.R[k].mean()-A.R.mean()
            if best is None or gain>best[0]: best=(gain,f,qq,keep,thr)
gain,f,qq,keep,thr=best
k=Bh[f]>=thr if keep=='high' else Bh[f]<=thr
print(f'\nЛучший фильтр на 1-й половине: {f} {keep} (порог {thr:.4f}), прибавка R на 1-й половине {gain:+.3f}')
print(f'2-я половина: все {len(Bh)} сделок R {Bh.R.mean():+.3f} (сумма {Bh.R.sum():+.1f}); оставлено {k.sum()} R {Bh.R[k].mean():+.3f} (сумма {Bh.R[k].sum():+.1f}); отброшено R {Bh.R[~k].mean():+.3f}; t {tstat(Bh.R[k])-0:.2f}')
pd.DataFrame([dict(feature=f,keep=keep,thr=thr,gain_first=gain,n2=len(Bh),R2_all=Bh.R.mean(),n2_kept=int(k.sum()),R2_kept=Bh.R[k].mean(),R2_dropped=Bh.R[~k].mean())]).to_csv(O+'testB_filter.csv.gz',index=False)
T[['id','symbol','opened','side','R','fast_stop','half']+X].to_csv(O+'testB_trades_features.csv.gz',index=False)
