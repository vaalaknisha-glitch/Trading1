import sys; sys.path.insert(0,'/home/user/trading/_research/scalp_limit_2026-10-25')
import numpy as np, pandas as pd, scalp_1m as m
from pathlib import Path
root=Path('/home/user/sd'); sym='SOLUSDT'
d=m.load(root,sym,['2026-07','2026-08','2026-09']); s=m.state(d,m.load(root,'BTCUSDT',['2026-07','2026-08','2026-09']))
rng=np.random.default_rng(0)
idx=np.flatnonzero(np.isin(pd.to_datetime(d.index.to_numpy(),unit='s').to_period('M').astype(str),['2026-08']))[::20]
idx=idx[np.isfinite(s['atr'][idx])][:300]
def brute(i,L,side,tpd,sld):
    for j in range(1,m.W+1):
        lo,hi=s['l'][i+j],s['h'][i+j]
        if side>0 and lo<=L*(1-m.PEN): break
        if side<0 and hi>=L*(1+m.PEN): break
    else: return np.nan
    tp=L+side*tpd; sl=L-side*sld
    for k in range(0,m.H+1):
        q=i+j+k; lo,hi,op=s['l'][q],s['h'][q],s['o'][q]
        stop = (lo<=sl) if side>0 else (hi>=sl)
        take = k>0 and ((hi>=tp+m.PEN*L) if side>0 else (lo<=tp-m.PEN*L))
        if stop:
            ex=sl
            if k>0 and ((side>0 and op<sl) or (side<0 and op>sl)): ex=op
            return side*(ex-L)/L-m.MAKER-m.TAKER-m.SLIP
        if take: return side*(tp-L)/L-2*m.MAKER
    return side*(s['c'][i+j+m.H]-L)/L-m.MAKER-m.TAKER-m.SLIP
err=0
for side in (1,-1):
  for g in (0.0,1.0,2.0):
    L=s['c'][idx]-side*g*s['atr'][idx]
    a,_=m.simulate(s,idx,L,side,1.5*s['atr'][idx],1.0*s['atr'][idx])
    b=np.array([brute(i,l,side,1.5*s['atr'][i],1.0*s['atr'][i]) for i,l in zip(idx,L)])
    same=np.isclose(a,b,equal_nan=True,atol=1e-9)
    print(side,g,same.mean(),np.nanmean(a),np.isfinite(a).mean()); err+=(~same).sum()
