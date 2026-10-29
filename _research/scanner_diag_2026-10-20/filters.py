import pandas as pd,numpy as np
t=pd.read_csv('trades_prepped.csv.gz').merge(pd.read_csv('sim_brackets.csv.gz'),on='id')
t=t.sort_values('opened').reset_index(drop=True)
mid=t.opened.iloc[len(t)//2];t['half']=np.where(t.opened<mid,1,2)
print('half split at',pd.to_datetime(mid,unit='s'))
top3=t.groupby('symbol').R.sum().nlargest(3).index.tolist();print('top3 coins',top3)
F={
 'SHORT only':t.side=='SHORT','LONG only':t.side=='LONG',
 'skip 00-05 UTC':~t.hour.between(0,5),'skip 12-17 UTC':~t.hour.between(12,17),'only 06-11,18-23':t.hour.between(6,11)|t.hour.between(18,23),
 'rvol5m12<1.9':t.f_5m_rvol_12<1.9,'rvol5m12<1.5':t.f_5m_rvol_12<1.5,'rvol5m12<2.5':t.f_5m_rvol_12<2.5,
 'pred>0.02':t.pred>0.02,'pred>0.05':t.pred>0.05,'pred>0.10':t.pred>0.10,
 'stop%>=1.2':t.stop_pct>=1.2,'stop%>=1.0':t.stop_pct>=1.0,'stop%>=1.5':t.stop_pct>=1.5,'stop%<=4.3':t.stop_pct<=4.3,'stop%<=3':t.stop_pct<=3,'stop% 1.2-4.3':t.stop_pct.between(1.2,4.3),
 'al1h12>0':t.al_1h_return_atr_12>0,'al1h24>0':t.al_1h_return_atr_24>0,'al1h72>0':t.al_1h_return_atr_72>0,'al15m12>0':t.al_15m_return_atr_12>0,'al5m12>0':t.al_5m_return_atr_12>0,
 'al1h12<0':t.al_1h_return_atr_12<0,'al15m12<0':t.al_15m_return_atr_12<0,
 'adx15>36':t.f_15m_adx>36,'adx15>27':t.f_15m_adx>27,
}
def ev(col,label):
    base=t[col].mean();out=[]
    for name,mask in F.items():
        k=t[mask];r=t[~mask]
        h=[k[k.half==i][col].mean() for i in (1,2)];hb=[t[t.half==i][col].mean() for i in (1,2)]
        nt=k[~k.symbol.isin(top3)];ntb=t[~t.symbol.isin(top3)]
        srt=k[col].sort_values(ascending=False);tot=srt.sum()
        top5=srt.head(5).sum()
        out.append(dict(metric=label,filter=name,n=len(k),sumR=k[col].sum(),meanR=k[col].mean(),base_meanR=base,uplift=k[col].mean()-base,
            H1=h[0],H1_base=hb[0],H2=h[1],H2_base=hb[1],no_top3=nt[col].mean(),no_top3_base=ntb[col].mean(),
            sum_minus_top5=tot-top5,t_stat=k[col].mean()/k[col].std()*np.sqrt(len(k))))
    return pd.DataFrame(out)
res=pd.concat([ev('R','actual'),ev('k2_t2R_Rbig','static2ATR_cost07/12'),ev('k3_tOrig_Rbig','3ATR_origT_cost07/12')])
res['pass']=(res.uplift>0)&(res.H1>res.H1_base)&(res.H2>res.H2_base)&(res.no_top3>res.no_top3_base)&(res.sum_minus_top5>0)
res.round(3).to_csv('filters.csv.gz',index=False)
pd.set_option('display.width',250);pd.set_option('display.max_rows',200)
print(res.round(3).drop(columns=['metric']).to_string())
