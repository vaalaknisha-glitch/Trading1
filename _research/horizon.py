import numpy as np, pandas as pd, sys, json, time
from sklearn.ensemble import HistGradientBoostingRegressor

D = np.load("/mnt/user-data/uploads/Trading/_research/ada_hbar_1m.npz")
COST_TAKER = 0.0012   # 0.05%+0.05% taker fees + ~0.02% spread/slippage
COST_MAKER = 0.0005   # optimistic limit-order scenario

def bars5(a):
    df = pd.DataFrame(a, columns=["t","o","h","l","c","v","tbv","n"])
    df["t"] = pd.to_datetime(df.t, unit="s", utc=True)
    df = df.set_index("t")
    r = df.resample("5min").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum","tbv":"sum","n":"sum"}).dropna()
    return r

def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/n).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/n).mean()
    return 100 - 100/(1+up/dn)

def feats(b, other):
    f = pd.DataFrame(index=b.index)
    lc = np.log(b.c)
    for k in [1,3,6,12,24,48,96,288,864]:
        f[f"r{k}"] = lc.diff(k)
    r1 = lc.diff()
    for k in [12,48,288]:
        f[f"vol{k}"] = r1.rolling(k).std()
    tr = pd.concat([b.h-b.l, (b.h-b.c.shift()).abs(), (b.l-b.c.shift()).abs()],axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14).mean()/b.c
    f["atr168"] = tr.rolling(168).mean()/b.c
    f["atr_ratio"] = f.atr14/f.atr168
    for n in [14, 168]:
        f[f"rsi{n}"] = rsi(b.c, n)
    for s in [20,50,200,600,2400]:
        f[f"ema{s}"] = b.c/b.c.ewm(span=s).mean()-1
    lv = np.log1p(b.v)
    for k in [48,288]:
        f[f"vz{k}"] = (lv-lv.rolling(k).mean())/lv.rolling(k).std()
    tb = b.tbv/b.v.replace(0,np.nan)
    for k in [1,12,48]:
        f[f"tb{k}"] = tb.rolling(k).mean()
    for k in [48,288,2016]:
        hi = b.h.rolling(k).max(); lo = b.l.rolling(k).min()
        f[f"pos{k}"] = (b.c-lo)/(hi-lo)
    f["hour"] = b.index.hour; f["dow"] = b.index.dayofweek
    olc = np.log(other.c.reindex(b.index).ffill())
    for k in [12,48,288]:
        f[f"or{k}"] = olc.diff(k)
    return f

HORIZONS = {"15m":3,"30m":6,"1h":12,"2h":24,"4h":48,"8h":96,"24h":288}

def run():
    B = {s: bars5(D[s]) for s in ["ADA","HBAR"]}
    F = {"ADA": feats(B["ADA"],B["HBAR"]), "HBAR": feats(B["HBAR"],B["ADA"])}
    out = {"move": {}, "wf": {}}
    # Part A: typical move vs cost
    for s,b in B.items():
        lc = np.log(b.c)
        out["move"][s] = {h: float(np.median(np.abs(lc.shift(-k)-lc).dropna())) for h,k in HORIZONS.items()}
    # Part B: walk-forward
    months = pd.date_range(B["ADA"].index[0].normalize()+pd.offsets.MonthBegin(5), B["ADA"].index[-1], freq="MS")
    for h,k in HORIZONS.items():
        t0=time.time()
        X=[];Y=[];T=[];S=[];ENT=[]
        for s in B:
            b=B[s]; f=F[s]
            entry = b.o.shift(-1)              # enter next bar open
            exitp = b.c.shift(-k)              # exit at close of bar t+k
            y = np.log(exitp/entry)
            m = f.notna().all(axis=1) & y.notna()
            X.append(f[m]); Y.append(y[m]); S += [s]*int(m.sum())
        X = pd.concat(X); Y = pd.concat(Y); S = np.array(S)
        idx = X.index
        step = max(1, k//3)
        res = []
        for mi in range(len(months)):
            ts = months[mi]; te = months[mi+1] if mi+1 < len(months) else idx.max()+pd.Timedelta("1min")
            tr = idx < ts - pd.Timedelta(minutes=5*k+5)
            te_m = (idx >= ts) & (idx < te)
            if te_m.sum()==0: continue
            # subsample training rows to reduce overlap
            trpos = np.where(tr)[0][::step]
            yc = Y.values[trpos]; lim = np.quantile(np.abs(yc), 0.99); yc = np.clip(yc,-lim,lim)
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                    min_samples_leaf=200, l2_regularization=10, random_state=0)
            mdl.fit(X.values[trpos], yc)
            ptr = mdl.predict(X.values[trpos])
            pte = mdl.predict(X.values[te_m])
            yte = Y.values[te_m]; ste = S[te_m]; tte = idx[te_m]
            for q in [0.8, 0.9, 0.95]:
                thr = np.quantile(np.abs(ptr), q)
                # non-overlapping trades per symbol
                for sym in ["ADA","HBAR"]:
                    sel = np.where(ste==sym)[0]; busy_until = None
                    for i in sel:
                        if busy_until is not None and tte[i] <= busy_until: continue
                        if abs(pte[i]) >= thr:
                            side = np.sign(pte[i])
                            res.append(dict(q=q, month=str(ts.date()), sym=sym, side=int(side), gross=float(side*yte[i]),
                                            t=str(tte[i])))
                            busy_until = tte[i] + pd.Timedelta(minutes=5*k)
            # correlation of prediction with outcome (information coefficient)
            res.append(dict(q="ic", month=str(ts.date()), ic=float(pd.Series(pte).corr(pd.Series(yte), method="spearman"))))
        out["wf"][h] = res
        print(h, "done", round(time.time()-t0), "s", flush=True)
    json.dump(out, open("/home/claude/research/horizon_res.json","w"))

run()
