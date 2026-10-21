# Проверка симулятора продолжения: сделки, закрытые стопом/целью/временем, проигрываем с последнего решения ИИ
import pandas as pd,numpy as np
from common import *
t=pd.read_csv('trades.csv.gz');ev=pd.read_csv('exit_events.csv.gz')
MULT={'PROTECT':1.,'EXTEND':2.,'RIDE':3.};out=[]
for _,r in t[t.reason.isin(['STOP','TARGET','TIME'])].iterrows():
    e=ev[(ev.symbol==r.symbol)&(ev.t>=r.opened)&(ev.t<=r.closed)&ev.has_before].sort_values('t')
    if not len(e): continue
    m=bars(r.symbol);d=1 if r.side=='LONG' else -1;a=r.atr;raw=r.entry/(1+d*SLIP);rawx=r.exit/(1-d*SLIP)
    nk=e[e.action.isin(list(MULT))];tr=MULT[nk.action.iloc[-1]] if len(nk) else None
    last=e.iloc[-1];i0=np.searchsorted(m[:,0],np.ceil(r.opened/60)*60);j=np.searchsorted(m[:,0],np.floor(last.t/60)*60)
    seg=m[i0:j];best=raw if not len(seg) else (max(raw,seg[:,2].max()) if d==1 else min(raw,seg[:,3].min()))
    tg=None if pd.isna(last.target) else last.target
    ex,why,_=walk(m,d,j+1,r.opened+6*3600,last.stop,tg,a,raw,best=best,trail=tr,def_trail_from=None if tr else (raw,2*a))
    if ex is None: continue
    out.append(dict(id=r.id,reason=r.reason,sim_why=why,act=Rv(raw,rawx,d,a,.0007),sim=Rv(raw,ex,d,a,.0007)))
o=pd.DataFrame(out);o.to_csv('validate_cont.csv.gz',index=False)
print(len(o),'reason match',(o.reason==o.sim_why).mean().round(3),'sum act',o.act.sum().round(2),'sum sim',o.sim.sum().round(2),'corr',o[['act','sim']].corr().iloc[0,1].round(3),'MAE',(o.act-o.sim).abs().mean().round(3))
