"""Volume-confirmed relative breakout (follow). Robustness checks."""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
c15 = pd.read_pickle("c15.pkl"); t15 = pd.read_pickle("t15.pkl")
START = pd.Timestamp("2023-12-01", tz="UTC")
Y = [pd.Timestamp(x, tz="UTC") for x in ["2023-12-01", "2024-10-11", "2025-10-11", "2027-01-01"]]
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
TAK = {s: (0.0007 if s in LIQ else 0.0012) for s in c15.columns}
MK = 0.0003

c = c15.resample("1h").last(); tv = t15.resample("1h").sum()
lc = np.log(c); r1 = lc.diff()
mkt = r1.median(axis=1)
rel = r1.sub(mkt, axis=0)
sd = rel.rolling(24 * 7).std()
z = rel / sd
lt = np.log1p(tv); vz = (lt - lt.rolling(24 * 7).mean()) / lt.rolling(24 * 7).std()
ok = (c.notna().cumsum() > 24 * 30) & c.notna()
# 15m closes for delayed entry
c15a = c15

def trades(zt=3.0, vt=2.0, H=8, delay_15m=0, hedge=False, cooldown=None):
    trig = (z.abs() >= zt) & (vz >= vt) & ok
    out = []
    cd = cooldown or H
    for j, s in enumerate(c.columns):
        idx = np.flatnonzero(trig[s].values); last = -10**9
        for i in idx:
            if i - last < cd or c.index[i] < START or i + H >= len(c): continue
            last = i
            d = np.sign(z[s].iat[i])
            t0 = c.index[i] + pd.Timedelta(minutes=15 * delay_15m)   # bar label = hour start; close at +1h
            # entry price: close of the trigger hour (+ optional 15m delays)
            if delay_15m == 0:
                p0 = c[s].iat[i]
            else:
                k = c15a.index.get_indexer([c.index[i] + pd.Timedelta(minutes=45 + 15 * delay_15m)])[0]
                if k < 0 or not np.isfinite(c15a[s].iat[k]): continue
                p0 = c15a[s].iat[k]
            p1 = c[s].iat[i + H]
            ret = d * np.log(p1 / p0)
            if hedge:
                ret -= d * (lc.iloc[i + H].median() - lc.iloc[i].median()) if False else d * mkt.iloc[i + 1:i + H + 1].sum()
            out.append(dict(sym=s, t=c.index[i], dir=d, z=z[s].iat[i], vz=vz[s].iat[i], g=ret, tc=2 * TAK[s]))
    return pd.DataFrame(out)

def line(df, lab):
    if len(df) < 30: return f"{lab:45s} n={len(df)}"
    g = df.g; mt = g - (df.tc / 2 + MK)           # taker entry, maker exit
    yrs = "/".join(f"{mt[(df.t >= Y[a]) & (df.t < Y[a + 1])].mean()*1e4:+.0f}" for a in range(3))
    top = g.sort_values(ascending=False); share = top.iloc[:max(1, len(g)//20)].sum() / g.sum() if g.sum() > 0 else np.nan
    return (f"{lab:45s} n={len(df):5d} gross {g.mean()*1e4:+6.1f} | med {g.median()*1e4:+5.1f} | win {(g>0).mean():.0%} | "
            f"net taker/taker {(g-df.tc).mean()*1e4:+6.1f} | taker-in/maker-out {mt.mean()*1e4:+6.1f} [yrs {yrs}] | "
            f"maker/maker {(g-2*MK).mean()*1e4:+6.1f} | top5% share {share:.0%}")

base = trades()
print(line(base, "BASE z>=3 vz>=2 H8"))
print("\n-- parameter grid (taker-in/maker-out net bp) --")
grid = []
for zt in [2.5, 3, 3.5, 4]:
    for vt in [1.5, 2, 2.5, 3]:
        for H in [4, 8, 12]:
            df = trades(zt, vt, H)
            if len(df) < 50: continue
            mt = df.g - (df.tc / 2 + MK)
            grid.append(dict(z=zt, v=vt, H=H, n=len(df), gross=df.g.mean() * 1e4, net=mt.mean() * 1e4,
                             y_pos=sum(mt[(df.t >= Y[a]) & (df.t < Y[a + 1])].mean() > 0 for a in range(3))))
G = pd.DataFrame(grid)
print(G.pivot_table(index=["z", "v"], columns="H", values="net").round(1).to_string())
print("share of grid with net>0:", round((G.net > 0).mean(), 2), " with all 3 years >0:", round((G.y_pos == 3).mean(), 2))
print("\n-- splits for BASE --")
print(line(base[base.dir > 0], "up-moves (long)"))
print(line(base[base.dir < 0], "down-moves (short)"))
print(line(base[base.sym.isin(LIQ)], "majors"))
print(line(base[~base.sym.isin(LIQ)], "alts"))
for d in [1, 2, 4]:
    print(line(trades(delay_15m=d), f"entry delayed {15*d}m"))
print(line(trades(hedge=True), "market-hedged (minus median coin)"))
pc = base.groupby("sym").g.sum().sort_values()
print("\ncoins positive:", (pc > 0).sum(), "/", len(pc), " | worst:", pc.head(3).round(3).to_dict(), " best:", pc.tail(3).round(3).to_dict())
ex = base[~base.sym.isin(pc.tail(3).index)]
print(line(ex, "BASE without 3 best coins"))
base.to_pickle("vbo_base.pkl")
