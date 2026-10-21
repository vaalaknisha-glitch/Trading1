# Задача B: лимитный (maker) вход по лучшей цене своей стороны и лимитный выход по цели, на 1m свечах Binance
import pandas as pd,numpy as np
from common import *
MK=0.0002  # maker без проскальзывания
t=pd.read_csv('trades.csv.gz').sort_values('opened').reset_index(drop=True)
V=pd.read_csv(f'exit_variants_slip{STOP_SLIP_ATR}.csv.gz')[['id','actual_R07','actual_Rbig','fix_R07','fix_Rbig']]
rows=[]
for _,r in t.iterrows():
    m=bars(r.symbol);d=1 if r.side=='LONG' else -1;a=r.atr;tk=tick(r.symbol)
    raw=r.entry/(1+d*SLIP);rawx=r.exit/(1-d*SLIP);cb=0.0007 if r.symbol in BIG else 0.0012;tend=r.opened+6*3600
    i0=np.searchsorted(m[:,0],np.ceil(r.opened/60)*60)
    L=raw-d*tk  # лучшая цена своей стороны при спреде 1 тик
    o=dict(id=r.id,symbol=r.symbol,opened=r.opened,reason=r.reason,tick_bps=tk/raw*1e4)
    seg=m[i0:i0+5];adv=seg[:,3] if d==1 else seg[:,2]
    for mode,lvl in [('touch',L),('strict',L-d*tk)]:
        hit=np.nonzero(d*(adv-lvl)<=0)[0];j=int(hit[0]) if len(hit) else 99
        for N in [1,2,5]: o[f'{mode}_{N}']=j<N
        o[f'{mode}_j']=j
        for c,k in [(.0007,'07'),(cb,'big')]:
            if j<5:
                o[f'{mode}_act_R{k}']=Rv(L,rawx,d,a,c,cin=MK,cout=c)
                ex,why,_=walk(m,d,i0+j,tend,L-d*2*a,L+d*4*a,a,L,stop_only_first=True)
                o[f'{mode}_fix_R{k}']=Rv(L,ex,d,a,c,cin=MK,cout=c)
                ex2,why2,_=walk(m,d,i0+j,tend,L-d*2*a,L+d*4*a,a,L,stop_only_first=True,strict=tk)
                o[f'{mode}_fixLT_R{k}']=Rv(L,ex2,d,a,c,cin=MK,cout=MK if why2=='TARGET' else c)
            else:
                for v in ['act','fix','fixLT']: o[f'{mode}_{v}_R{k}']=0.0
    # лимитный выход по цели без лимитного входа (фикс. заявка от сигнала)
    for c,k in [(.0007,'07'),(cb,'big')]:
        ex,why,_=walk(m,d,i0,tend,raw-d*2*a,raw+d*4*a,a,raw);o[f'fixT_touch_R{k}']=Rv(raw,ex,d,a,c,cout=MK if why=='TARGET' else c)
        ex,why,_=walk(m,d,i0,tend,raw-d*2*a,raw+d*4*a,a,raw,strict=tk);o[f'fixT_strict_R{k}']=Rv(raw,ex,d,a,c,cout=MK if why=='TARGET' else c)
        o[f'actT_R{k}']=Rv(raw,rawx,d,a,c,cout=MK if r.reason=='TARGET' else c)
    rows.append(o)
S=pd.DataFrame(rows).merge(V,on='id');S.to_csv(f'limit_trades_slip{STOP_SLIP_ATR}.csv.gz',index=False)
mid=S.opened.min()+(S.opened.max()-S.opened.min())/2;h2=S.opened>=mid
print('tick bps median',S.tick_bps.median().round(2))
fr=[];
for mode in ['touch','strict']:
    for N in [1,2,5]:
        f=S[f'{mode}_{N}'];fr.append(dict(mode=mode,N=N,fill=f.mean(),R_act_filled=S.actual_R07[f].mean(),R_act_missed=S.actual_R07[~f].mean(),
            R_fix_filled=S.fix_R07[f].mean(),R_fix_missed=S.fix_R07[~f].mean(),n_missed=(~f).sum(),missed_win_share=(S.actual_R07[~f]>0).mean(),filled_win_share=(S.actual_R07[f]>0).mean()))
F=pd.DataFrame(fr);F.to_csv('limit_fill_rates.csv.gz',index=False);pd.set_option('display.width',250);print(F.round(3).to_string())
res=[]
for k in ['07','big']:
    for name,col in [('taker факт',f'actual_R{k}'),('taker фикс.заявка',f'fix_R{k}'),('limit-вход касание, факт',f'touch_act_R{k}'),('limit-вход проход, факт',f'strict_act_R{k}'),
                     ('limit-вход касание, фикс',f'touch_fix_R{k}'),('limit-вход проход, фикс',f'strict_fix_R{k}'),('limit-вход проход + limit-цель, фикс',f'strict_fixLT_R{k}'),
                     ('limit-цель касание, фикс',f'fixT_touch_R{k}'),('limit-цель проход, фикс',f'fixT_strict_R{k}'),('limit-цель, факт (только TARGET)',f'actT_R{k}')]:
        s=stats(name,S,col);s['costs']='0.07' if k=='07' else '0.07/0.12';res.append(s)
R=pd.DataFrame(res);R.to_csv(f'limit_results_slip{STOP_SLIP_ATR}.csv.gz',index=False);print(R.round(3).to_string())
