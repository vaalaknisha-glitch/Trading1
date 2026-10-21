# Задача A: варианты выхода на 1m свечах от фактического входа
import pandas as pd,numpy as np,json
from common import *
t=pd.read_csv('trades.csv.gz').sort_values('opened').reset_index(drop=True)
ev=pd.read_csv('exit_events.csv.gz')
MULT={'PROTECT':1.,'EXTEND':2.,'RIDE':3.}
rows=[]
for _,r in t.iterrows():
    m=bars(r.symbol);d=1 if r.side=='LONG' else -1;a=r.atr
    raw=r.entry/(1+d*SLIP);rawx=r.exit/(1-d*SLIP);cb=0.0007 if r.symbol in BIG else 0.0012
    i0=np.searchsorted(m[:,0],np.ceil(r.opened/60)*60);tend=r.opened+6*3600
    o=dict(id=r.id,symbol=r.symbol,opened=r.opened,side=r.side,reason=r.reason,big=r.symbol in BIG,tick=tick(r.symbol))
    o['actual_R07']=Rv(raw,rawx,d,a,.0007);o['actual_Rbig']=Rv(raw,rawx,d,a,cb);o['pnl_R']=r.pnl/(r.qty*(abs(r.entry-r.initial_stop)+2*r.entry*.0007))
    S,T1,T2=raw-d*2*a,raw+d*2*a,raw+d*4*a
    # (2) фиксированная заявка 2ATR/2R 6ч
    ex,why,_=walk(m,d,i0,tend,S,T2,a,raw);o['fix_why']=why
    o['fix_R07'],o['fix_Rbig']=Rv(raw,ex,d,a,.0007),Rv(raw,ex,d,a,cb)
    # (5) безубыток после +1R, цель 2R
    ex5,why5,_=walk(m,d,i0,tend,S,T2,a,raw,be_at=T1);o['be_why']=why5
    o['be_R07'],o['be_Rbig']=Rv(raw,ex5,d,a,.0007),Rv(raw,ex5,d,a,cb)
    # (4a) 50% на +1R, остаток = вариант 5
    ex1,why1,_=walk(m,d,i0,tend,S,T1,a,raw)
    for c,k in [(.0007,'07'),(cb,'big')]: o['part_fix_R'+k]=.5*Rv(raw,ex1,d,a,c)+.5*o['be_R'+k]
    # (4b) 50% на +1R, остаток по факту, но со стопом в безубыток после +1R
    ic=np.searchsorted(m[:,0],np.floor(r.closed/60)*60)  # свеча закрытия
    seg=m[i0:ic];fav=seg[:,2] if d==1 else seg[:,3];hit=np.nonzero(d*(fav-T1)>=0)[0]
    if len(hit):
        j=hit[0];adv=(seg[j+1:,3] if d==1 else seg[j+1:,2]);bh=np.nonzero(d*(adv-raw)<=0)[0]
        rem=raw-d*STOP_SLIP_ATR*a if len(bh) else rawx;o['part_act_hit']=True;o['part_act_be']=bool(len(bh))
        for c,k in [(.0007,'07'),(cb,'big')]: o['part_act_R'+k]=.5*Rv(raw,T1,d,a,c)+.5*Rv(raw,rem,d,a,c)
    else:
        o['part_act_hit']=False;o['part_act_be']=False
        for k in ['07','big']: o['part_act_R'+k]=o['actual_R'+('07' if k=='07' else 'big')]
    # (3) ИИ закрывает досрочно только при преимуществе > порога; иначе держим текущие стоп/цель/трейл
    marg=-max(r.v_KEEP,r.v_PROTECT,r.v_EXTEND,r.v_RIDE) if r.reason=='LEARNED_EXIT' else np.nan;o['close_margin']=marg
    if r.reason=='LEARNED_EXIT':
        j0=np.searchsorted(m[:,0],np.ceil(r.closed/60)*60)
        tg=None if pd.isna(r.target) else r.target;tr=None if pd.isna(r.dyn_trail) else r.dyn_trail
        exc,whyc,tc=walk(m,d,j0,tend,r.stop,tg,a,raw,best=r.best,trail=tr,def_trail_from=None if tr else (raw,2*a))
        if exc is None: exc,whyc=rawx,'NODATA'
        o['cont_why']=whyc;o['cont_R07'],o['cont_Rbig']=Rv(raw,exc,d,a,.0007),Rv(raw,exc,d,a,cb)
    for thr in [0.1,0.2,0.3]:
        use=r.reason=='LEARNED_EXIT' and marg<thr
        for k in ['07','big']: o[f'ai{thr}_R{k}']=o['cont_R'+k] if use else o['actual_R'+k]
    rows.append(o)
S=pd.DataFrame(rows);S.to_csv(f'exit_variants_slip{STOP_SLIP_ATR}.csv.gz',index=False)
print(S[['actual_R07','pnl_R']].sum(),S.fix_why.value_counts(),S.cont_why.value_counts())
res=[]
for k in ['07','big']:
    for v in ['actual','fix','ai0.1','ai0.2','ai0.3','part_fix','part_act','be']:
        s=stats(v,S,f'{v}_R{k}');s['costs']='0.07' if k=='07' else '0.07/0.12'
        dlt=S[f'{v}_R{k}']-S[f'actual_R{k}'];s['vs_actual']=dlt.sum();s['vs_actual_t']=dlt.mean()/dlt.std()*np.sqrt(len(dlt)) if dlt.std()>0 else np.nan
        mid=S.opened.min()+(S.opened.max()-S.opened.min())/2;s['vs_h1']=dlt[S.opened<mid].sum();s['vs_h2']=dlt[S.opened>=mid].sum()
        res.append(s)
R=pd.DataFrame(res);R.to_csv(f'exit_results_slip{STOP_SLIP_ATR}.csv.gz',index=False)
pd.set_option('display.width',250);print(R.round(3).to_string())
