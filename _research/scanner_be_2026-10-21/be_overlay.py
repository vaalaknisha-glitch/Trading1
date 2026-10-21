# «Чаще в безубыток» и «тугой трейлинг» поверх фактического ИИ-выхода сканера.
# Доп. стоп накладывается на фактический путь сделки от входа до свечи закрытия:
# если он срабатывает раньше факта — выход по нему (минус проскальзывание 0.12 ATR), иначе факт.
# Перенос стопа применяется со следующей 1m свечи (консервативно). Издержки 0.07/0.12 за сторону.
import sys,pandas as pd,numpy as np
sys.path.insert(0,'../scanner_exit_limit_2026-10-21')
from common import bars,BIG,SLIP,STOP_SLIP_ATR,Rv,stats
t=pd.read_csv('trades.csv.gz').sort_values('opened').reset_index(drop=True)
# (имя, порог включения в R, где ставить стоп: ('be',запас) = вход+комиссии, ('trail',k) = лучшая цена − k R)
V=[('be0.5',0.5,'be'),('be0.7',0.7,'be'),('be1.0',1.0,'be'),
   ('trail1.0_from1',1.0,('trail',1.0)),('trail0.75_from1',1.0,('trail',0.75)),('trail0.5_from1',1.0,('trail',0.5)),
   ('trail0.75_from1.5',1.5,('trail',0.75)),('be0.5+trail0.75',None,'combo')]
rows=[]
for _,r in t.iterrows():
    m=bars(r.symbol);d=1 if r.side=='LONG' else -1;a=r.atr
    raw=r.entry/(1+d*SLIP);rawx=r.exit/(1-d*SLIP);c=0.0007 if r.symbol in BIG else 0.0012
    R1=2*a+2*raw*c  # 1R в цене (как в Rv)
    i0=np.searchsorted(m[:,0],np.ceil(r.opened/60)*60);ic=np.searchsorted(m[:,0],np.floor(r.closed/60)*60)
    seg=m[i0:ic];o=dict(id=r.id,symbol=r.symbol,opened=r.opened,side=r.side,reason=r.reason,exit_action=r.exit_action)
    o['actual']=Rv(raw,rawx,d,a,c)
    hi=seg[:,2] if d==1 else seg[:,3];lo=seg[:,3] if d==1 else seg[:,2]
    fav=d*(np.maximum.accumulate(hi*d)*d-raw)/R1 if len(seg) else np.array([])  # лучший ход в R к концу каждой свечи
    o['mfe']=float(fav.max()) if len(fav) else 0.0
    bel=raw*(1+d*2*c)  # вход + комиссии туда-обратно
    for name,thr,kind in V:
        ex=None
        for j in range(1,len(seg)):
            b=fav[j-1];lv=None
            if kind=='be' and b>=thr: lv=bel
            elif kind=='combo':
                cand=[bel] if b>=0.5 else []
                if b>=1.0: cand.append(raw+d*(b-0.75)*R1)
                if cand: lv=max(cand) if d==1 else min(cand)
            elif isinstance(kind,tuple) and b>=thr: x=raw+d*(b-kind[1])*R1;lv=max(bel,x) if d==1 else min(bel,x)
            if lv is not None and d*(lo[j]-lv)<=0:
                op=seg[j,1];ex=(op if d*(op-lv)<=0 else lv)-d*STOP_SLIP_ATR*a;break
        o[name]=Rv(raw,ex,d,a,c) if ex is not None else o['actual'];o[name+'_hit']=ex is not None
    rows.append(o)
S=pd.DataFrame(rows);S.to_csv('be_overlay_trades.csv.gz',index=False)
res=[]
mid=S.opened.min()+(S.opened.max()-S.opened.min())/2
for v in ['actual']+[x[0] for x in V]:
    s=stats(v,S,v);dl=S[v]-S.actual;s['vs_actual']=dl.sum();s['vs_t']=dl.mean()/dl.std()*np.sqrt(len(dl)) if dl.std()>0 else np.nan
    s['vs_h1']=dl[S.opened<mid].sum();s['vs_h2']=dl[S.opened>=mid].sum();s['hits']=int(S[v+'_hit'].sum()) if v!='actual' else 0
    s['vs_no_top3']=dl[~S.symbol.isin(dl.groupby(S.symbol).sum().nlargest(3).index)].sum()
    res.append(s)
R=pd.DataFrame(res);R.to_csv('be_overlay_results.csv.gz',index=False)
pd.set_option('display.width',250);print(len(S));print(R.round(2).to_string())
# сколько прибыли отдают обратно: сделки с MFE>=1.5R
g=S[S.mfe>=1.5];print('MFE>=1.5R:',len(g),'факт',round(g.actual.sum(),1),'средн. MFE',round(g.mfe.mean(),2),'по действию:',g.groupby(g.exit_action.fillna('-')).actual.agg(['count','mean']).round(2).to_dict())
