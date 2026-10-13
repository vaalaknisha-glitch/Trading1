import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
c15 = pd.read_pickle("c15.pkl")
fund = pd.read_pickle("fund.pkl").drop(columns=["NVDAUSDT", "SOXLUSDT"])
c = c15.resample("1h").last()                      # hourly closes (close at end of hour)
lc = np.log(c)
r1 = lc.diff()
age = c.notna().cumsum()
elig = (age > 24 * 30) & c.notna()
fund_h = fund.reindex(c.index).fillna(0.0)          # funding settled in that hour (applied to positions held)
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
TAKER = pd.Series({s: (0.0007 if s in LIQ else 0.0012) for s in c.columns})
MAKER = pd.Series(0.0003, index=c.columns)
vol = r1.rolling(24 * 7).std()
START = "2023-12-01"

def run(w, cost):
    w = w.where(elig, 0).fillna(0)
    g = w.abs().sum(axis=1).replace(0, np.nan)
    w = w.div(g, axis=0).fillna(0)
    wl = w.shift(1).fillna(0)
    gross = (wl * np.expm1(r1.fillna(0))).sum(axis=1)
    fp = -(wl * fund_h).sum(axis=1)
    tc = (w.diff().abs().fillna(0) * cost).sum(axis=1).shift(1).fillna(0)
    return pd.DataFrame({"gross": gross, "fund": fp, "cost": tc, "net": gross + fp - tc})[START:]

def st(p):
    n = p.net; d = n.resample("1D").sum()
    eq = (1 + d).cumprod()
    y = [d[a:b].mean() * 365 for a, b in [(None, "2024-10-10"), ("2024-10-11", "2025-10-10"), ("2025-10-11", None)]]
    return dict(ann=d.mean() * 365, Y1=y[0], Y2=y[1], Y3=y[2], sharpe=d.mean() / d.std() * np.sqrt(365),
                maxdd=(eq / eq.cummax() - 1).min(), gross=p.gross.resample("1D").sum().mean() * 365,
                cost=p.cost.resample("1D").sum().mean() * 365, turnover_day=None)

def tranche_xs(score, k, H):
    """cross-sectional long top-k / short bottom-k, H tranches each rebalanced every H hours."""
    sc = score.where(elig); rk = sc.rank(axis=1, pct=True)
    base = ((rk >= 1 - k).astype(float) - (rk <= k).astype(float)).where(sc.notna(), 0) / vol
    base = base.replace([np.inf, -np.inf], 0).fillna(0)
    base = base.div(base.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    idx = np.arange(len(base)); out = 0
    for o in range(H):
        out = out + base.where(pd.Series((idx + o) % H == 0, index=base.index), np.nan).ffill().fillna(0)
    return out / H

rows = []
def add(name, w):
    for cname, cost in [("taker", TAKER), ("maker", MAKER)]:
        s = st(run(w, cost)); s.update(name=name, cost_model=cname); rows.append(s)

# A. intraday cross-sectional momentum & reversal
for L in [1, 4, 12, 24]:
    for H in [1, 4, 8, 24]:
        if H < L / 4: continue
        sc = lc.diff(L)
        add(f"XS mom L{L}h H{H}h", tranche_xs(sc, 0.2, H))
        add(f"XS rev L{L}h H{H}h", tranche_xs(-sc, 0.2, H))
# residual vs BTC (idiosyncratic reversal/momentum)
for L in [4, 24]:
    res = lc.diff(L).sub(lc["BTCUSDT"].diff(L), axis=0)
    add(f"XS resid-mom vs BTC L{L}h H8h", tranche_xs(res, 0.2, 8))
    add(f"XS resid-rev vs BTC L{L}h H8h", tranche_xs(-res, 0.2, 8))

# B. volatility-compression breakout (per coin, time-series), hold H hours
hi24 = c.rolling(24).max().shift(1); lo24 = c.rolling(24).min().shift(1)
rng = (hi24 - lo24) / c
comp = rng.rank(pct=True) if False else (rng <= rng.rolling(24 * 30).quantile(0.2))
up = (c > hi24) & comp; dn = (c < lo24) & comp
for H in [4, 8, 24]:
    sig = up.astype(float) - dn.astype(float)
    hold = sig.replace(0, np.nan).ffill(limit=H - 1).fillna(0)
    add(f"Breakout after squeeze, hold {H}h", hold / vol)
    add(f"Fade breakout after squeeze, hold {H}h", -hold / vol)

# C. time of day: long all coins (EW) only in hour h, check hourly mean by UTC hour
hr = r1[START:].where(elig[START:]).mean(axis=1)
tod = hr.groupby(hr.index.hour).agg(["mean", "count"])
yr = hr.groupby([np.where(hr.index < pd.Timestamp("2025-04-01", tz="UTC"), "H1", "H2"), hr.index.hour]).mean().unstack(0)

# D. funding settlement: return from 1h before to 1h after 00/08/16 UTC vs funding sign
pre = lc.shift(-1) - lc.shift(1)    # around hour t
F = fund.reindex(c.index)
fd = []
for s in c.columns:
    f = F[s].dropna(); f = f[f.index.hour.isin([0, 8, 16])]
    pr = pre[s].reindex(f.index)
    fd.append(pd.DataFrame({"f": f.values, "r": pr.values}))
fd = pd.concat(fd).dropna()
fd["bucket"] = pd.cut(fd.f, [-1, -0.0003, 0, 0.000101, 0.0003, 1], labels=["<-0.03%", "-0.03..0", "0..0.01% (base)", "0.01..0.03%", ">0.03%"])

# E. BTC lead-lag on 15m: alt next-15m return vs BTC last-15m return
r15 = np.log(c15).diff()
btc = r15["BTCUSDT"]; alts = r15.drop(columns="BTCUSDT")
nxt = alts.shift(-1).mean(axis=1)
ll = pd.DataFrame({"btc": btc, "alt_next": nxt, "alt_now": alts.mean(axis=1)}).dropna()[START:]
ll["q"] = pd.qcut(ll.btc, 10, labels=False)

R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(R.pivot_table(index="name", columns="cost_model", values=["ann", "sharpe"], sort=False).round(2).to_string())
R.to_csv("intraday_results.csv", index=False)
print("\nTime of day: EW alt hourly mean return (bp) by UTC hour, two halves:")
print((yr * 1e4).round(2).T.to_string())
print("\nFunding settlement: mean log return t-1h..t+1h (bp) by funding quintile:")
print((fd.groupby("bucket").r.agg(["mean", "count"]).assign(mean=lambda x: x["mean"] * 1e4)).round(2).to_string())
print("\nBTC lead-lag (15m): by BTC 15m return decile -> alts same bar and NEXT bar (bp):")
print((ll.groupby("q")[["btc", "alt_now", "alt_next"]].mean() * 1e4).round(2).to_string())
