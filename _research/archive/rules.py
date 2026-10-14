import numpy as np,pandas as pd
D=np.load("/mnt/user-data/uploads/Trading/_research/ada_hbar_1m.npz")
rows=[]
for s in ["ADA","HBAR"]:
    a=D[s]; c=pd.Series(a[:,4],index=pd.to_datetime(a[:,0],unit="s"))
    h1=c.resample("1h").last().dropna(); lc=np.log(h1)
    print(s,"buy&hold year:",f"{(h1.iloc[-1]/h1.iloc[0]-1)*100:.0f}%")
    for look in [4,12,24,72,168]:
        for hold in [4,12,24,72]:
            sig=np.sign(lc.diff(look))
            fwd=lc.shift(-hold-1)-lc.shift(-1)
            idx=np.arange(look,len(lc)-hold-1,hold)   # non-overlapping
            g=(sig.iloc[idx]*fwd.iloc[idx]).dropna()
            lg=g[sig.iloc[idx].reindex(g.index)>0]; sh=g[sig.iloc[idx].reindex(g.index)<0]
            half=len(g)//2
            rows.append(dict(sym=s,look_h=look,hold_h=hold,n=len(g),mom_net_bp=(g.mean()-0.0012)*1e4,
               rev_net_bp=(-g.mean()-0.0012)*1e4,mom_long_bp=lg.mean()*1e4,mom_short_bp=sh.mean()*1e4,
               mom_h1=(g.iloc[:half].mean()-0.0012)*1e4,mom_h2=(g.iloc[half:].mean()-0.0012)*1e4))
r=pd.DataFrame(rows).round(1); pd.set_option("display.width",200)
print(r.to_string(index=False))
