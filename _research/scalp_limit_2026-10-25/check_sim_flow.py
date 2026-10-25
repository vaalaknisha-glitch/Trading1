import sys; sys.path.insert(0,'/home/user/trading/_research/scalp_limit_2026-10-25')
import numpy as np, scalp_flow as F
from pathlib import Path
tmp=Path('/home/user/sd/flowout/_by_sym')
s=F.grid('SOLUSDT',*F.load_sym(tmp,'SOLUSDT')); Fe,lv=F.features(s,None)
idx=np.flatnonzero((s['t']%30==0)&s['fresh']&np.isfinite(lv['u']))[3000:3400]
def brute(i,L,side,tpd,sld):
    for j in range(1,F.W+1):
        q=i+j
        if side>0 and s['lo'][q]<L: break
        if side<0 and s['hi'][q]>L: break
    else: return np.nan
    tp=L+side*tpd; sl=L-side*sld
    for k in range(0,F.H+1):
        q=i+j+k; lo,hi=s['lo'][q],s['hi'][q]; sp=s['ask'][q]-s['bid'][q]
        if side>0:
            if lo<=sl: ex=max(lo,sl-sp); return (ex-L)/L-F.MAKER-F.TAKER
            if k>0 and hi>tp: return (tp-L)/L-2*F.MAKER
        else:
            if hi>=sl: ex=min(hi,sl+sp); return (L-ex)/L-F.MAKER-F.TAKER
            if k>0 and lo<tp: return (L-tp)/L-2*F.MAKER
    q=i+j+F.H
    return ((s['bid'][q]-L)/L if side>0 else (L-s['ask'][q])/L)-F.MAKER-F.TAKER
u=lv['u'][idx]
for side in (1,-1):
  for o in (0.0,1.0):
    L=(s['bid'][idx] if side>0 else s['ask'][idx])-side*o*u
    a,_=F.simulate(s,idx,L,side,1.0*u,1.0*u)
    b=np.array([brute(i,l,side,uu,uu) for i,l,uu in zip(idx,L,u)])
    print(side,o,np.isclose(a,b,equal_nan=True,atol=1e-10).mean(),np.isfinite(a).mean(),np.nanmean(a)*100)
