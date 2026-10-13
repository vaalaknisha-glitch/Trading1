import pandas as pd, numpy as np, itertools, json
close = pd.read_pickle("close.pkl"); fund = pd.read_pickle("fund.pkl"); oi = pd.read_pickle("oi.pkl"); turn = pd.read_pickle("turn.pkl")
EXCL = ["NVDAUSDT", "SOXLUSDT"]
close = close.drop(columns=EXCL); fund = fund.drop(columns=EXCL); oi = oi.drop(columns=EXCL); turn = turn.drop(columns=EXCL)

# daily bars at 00:00 UTC
dc = close.resample("1D").last()
dret = np.log(dc).diff()
dfund = fund.resample("1D").sum()            # funding paid by longs during day
doi = oi.resample("1D").last()
dturn = turn.resample("1D").sum()
age = dc.notna().cumsum()
elig = (age > 30) & dc.notna()              # listed > 30 days
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
cost_rate = pd.Series({s: (0.0007 if s in LIQ else 0.0012) for s in dc.columns})  # per side, taker+slippage
vol = dret.rolling(30).std()

def run(w, name):
    """w: target weights decided at day t close, applied to day t+1."""
    w = w.where(elig, 0).fillna(0)
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)  # gross exposure 1
    wl = w.shift(1).fillna(0)
    r = np.expm1(dret.fillna(0))
    gross = (wl * r).sum(axis=1)
    fundpnl = -(wl * dfund.fillna(0)).sum(axis=1)
    cost = (w.diff().abs().fillna(w.abs()) * cost_rate).sum(axis=1).shift(1).fillna(0)
    net = gross + fundpnl - cost
    return pd.DataFrame({"gross": gross, "fund": fundpnl, "cost": cost, "net": net})["2023-12-15":]

def stats(p):
    n = p.net; out = {}
    for lab, s in [("all", n), ("Y1", n[:"2024-10-10"]), ("Y2", n["2024-10-11":"2025-10-10"]), ("Y3", n["2025-10-11":])]:
        out[lab] = s.mean() * 365
    eq = (1 + n).cumprod(); dd = (eq / eq.cummax() - 1).min()
    m = n.resample("ME").sum()
    return dict(ann=out["all"], Y1=out["Y1"], Y2=out["Y2"], Y3=out["Y3"], sharpe=n.mean() / n.std() * np.sqrt(365),
                maxdd=dd, mpos=(m > 0).mean(), gross_ann=p.gross.mean() * 365, fund_ann=p.fund.mean() * 365,
                cost_ann=p.cost.mean() * 365)

res = {}
ivol = 1 / vol
# 0. benchmarks
bw = pd.DataFrame(0.0, index=dc.index, columns=dc.columns); bw["BTCUSDT"] = 1
res["BTC buy&hold"] = stats(run(bw, "btc"))
res["Equal-weight long all"] = stats(run(elig.astype(float), "ew"))
# 1. time-series trend, rebalance daily, inverse-vol
for L in [7, 14, 30, 60, 90]:
    sig = np.sign(np.log(dc).diff(L))
    for mode in ["LS", "LONG", "SHORT"]:
        s = sig.clip(lower=0) if mode == "LONG" else (sig.clip(upper=0) if mode == "SHORT" else sig)
        res[f"TS trend {L}d {mode}"] = stats(run(s * ivol, ""))
# EMA crossover trend
for f_, s_ in [(10, 50), (20, 100)]:
    e1 = dc.ewm(span=f_).mean(); e2 = dc.ewm(span=s_).mean()
    res[f"EMA {f_}/{s_} LS"] = stats(run(np.sign(e1 - e2) * ivol, ""))
# 1b. trend with BTC regime filter: longs only when BTC above 50d EMA, shorts only when below
btc_up = (dc["BTCUSDT"] > dc["BTCUSDT"].ewm(span=50).mean())
for L in [30, 60]:
    sig = np.sign(np.log(dc).diff(L))
    s = sig.where(((sig > 0) & btc_up.values[:, None]) | ((sig < 0) & ~btc_up.values[:, None]), 0)
    res[f"TS trend {L}d + BTC regime"] = stats(run(s * ivol, ""))

# 2. cross-sectional momentum / reversal (weekly rebalance, top/bottom 20%)
def xs(score, k=0.2, rebal=7, longonly=False):
    sc = score.where(elig)
    rk = sc.rank(axis=1, pct=True)
    w = (rk >= 1 - k).astype(float) - (0 if longonly else (rk <= k).astype(float))
    w = w.where(sc.notna(), 0)
    keep = np.arange(len(w)) % rebal == 0
    w = w.where(pd.Series(keep, index=w.index), np.nan).ffill()
    return w
for L in [7, 14, 30, 60]:
    mom = np.log(dc).diff(L)
    res[f"XS momentum {L}d"] = stats(run(xs(mom) * ivol, ""))
    res[f"XS reversal {L}d"] = stats(run(xs(-mom) * ivol, ""))
for L in [1, 3]:
    mom = np.log(dc).diff(L)
    res[f"XS reversal {L}d daily"] = stats(run(xs(-mom, rebal=1) * ivol, ""))
# 3. funding carry: short high funding, long low funding (7d avg)
for L in [3, 7, 14]:
    fr = dfund.rolling(L).mean()
    res[f"XS carry funding {L}d"] = stats(run(xs(-fr) * ivol, ""))
# 4. OI signals
for L in [3, 7, 14]:
    doi_ch = np.log(doi).diff(L)
    res[f"XS OI growth {L}d (long high)"] = stats(run(xs(doi_ch) * ivol, ""))
    res[f"XS OI growth {L}d (long low)"] = stats(run(xs(-doi_ch) * ivol, ""))
    # price-OI divergence: price up & OI down = short covering (fade)
    pr = np.log(dc).diff(L)
    res[f"XS price-minus-OI {L}d"] = stats(run(xs(pr.rank(axis=1) - doi_ch.rank(axis=1)) * ivol, ""))

df = pd.DataFrame(res).T
pd.set_option("display.width", 250)
print((df[["ann", "Y1", "Y2", "Y3", "sharpe", "maxdd", "mpos", "gross_ann", "fund_ann", "cost_ann"]]*1).round(3).to_string())
df.to_csv("bt_results.csv")
