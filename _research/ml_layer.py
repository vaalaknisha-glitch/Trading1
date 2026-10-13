exec(open("/home/claude/rd/robust2.py").read().split("OLD=[")[0])
from sklearn.ensemble import HistGradientBoostingRegressor
H = 7
lc = np.log(dc)
# ---------- features per coin-day (all known at day close) ----------
feat = {}
for L in [1, 3, 7, 14, 30, 60]:
    m = lc.diff(L); feat[f"mom{L}"] = m; feat[f"mom{L}_rk"] = m.where(elig).rank(axis=1, pct=True)
for L in [7, 30]:
    feat[f"vol{L}"] = dret.rolling(L).std()
feat["vol_ratio"] = feat["vol7"] / feat["vol30"]
for L in [3, 7]:
    f = dfund.rolling(L).mean(); feat[f"fund{L}"] = f; feat[f"fund{L}_rk"] = f.where(elig).rank(axis=1, pct=True)
for L in [3, 7, 14]:
    o = np.log(doi).diff(L); feat[f"oi{L}"] = o; feat[f"oi{L}_rk"] = o.where(elig).rank(axis=1, pct=True)
lt = np.log1p(dturn)
feat["turn_z"] = (lt - lt.rolling(30).mean()) / lt.rolling(30).std()
feat["ema50"] = dc / dc.ewm(span=50).mean() - 1
feat["dd60"] = dc / dc.rolling(60).max() - 1
btc = lc["BTCUSDT"]
for L in [7, 30]:
    feat[f"btc{L}"] = pd.DataFrame({c: btc.diff(L) for c in dc.columns})
feat["age"] = np.log1p(age)
# target: next-H-day return relative to cross-sectional mean (entry next day close -> +H)
fwd = lc.shift(-H - 1) - lc.shift(-1)
fwd_rel = fwd.sub(fwd.where(elig).mean(axis=1), axis=0)

long = pd.concat({k: v.where(elig).stack(future_stack=True) for k, v in feat.items()}, axis=1)
long["y"] = fwd_rel.where(elig).stack(future_stack=True)
long = long.dropna(subset=["mom30", "vol30"])
dates = long.index.get_level_values(0)
X = long.drop(columns="y"); Y = long["y"]

months = pd.date_range(pd.Timestamp("2024-10-01", tz="UTC"), dc.index[-1], freq="MS")
pred = pd.Series(np.nan, index=long.index)
for i, m in enumerate(months):
    nxt = months[i + 1] if i + 1 < len(months) else dc.index[-1] + pd.Timedelta(days=1)
    tr = (dates < m - pd.Timedelta(days=H + 2)) & Y.notna()
    te = (dates >= m) & (dates < nxt)
    sub = np.where(tr)[0][::3]                                  # thin overlapping targets
    y = Y.values[sub]; lim = np.nanquantile(np.abs(y), .99)
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                        min_samples_leaf=300, l2_regularization=10, random_state=0)
    mdl.fit(X.values[sub], np.clip(y, -lim, lim))
    pred.iloc[np.where(te)[0]] = mdl.predict(X.values[te])
P = pred.unstack()
P = P.reindex(index=dc.index, columns=dc.columns)
start = months[0]
ic = P.loc[start:].corrwith(fwd_rel.loc[start:], axis=1, method="spearman")
print(f"ML rank-IC mean {ic.mean():.3f}  (t≈{ic.mean()/ic.std()*np.sqrt(len(ic.dropna())/7):.1f}, weekly-independent approx)")
base_score = (lc.diff(7).where(elig).rank(axis=1, pct=True) + lc.diff(14).where(elig).rank(axis=1, pct=True) + lc.diff(30).where(elig).rank(axis=1, pct=True)) / 3
ic_b = base_score.loc[start:].corrwith(fwd_rel.loc[start:], axis=1, method="spearman")
print(f"Baseline momentum-blend rank-IC mean {ic_b.mean():.3f}")

def per(p):
    p = p.loc[start:]; n = p.net
    eq = (1 + n).cumprod()
    return f"ann {n.mean()*365:+.2f} | Sharpe {n.mean()/n.std()*np.sqrt(365):.2f} | maxDD {(eq/eq.cummax()-1).min():.2f} | months+ {(n.resample('ME').sum()>0).mean():.0%}"
base = (tranche(lc.diff(7), .2, 7) + tranche(lc.diff(14), .2, 7) + tranche(lc.diff(30), .2, 7)) / 3
print("Test period:", start.date(), "..", dc.index[-1].date())
print("Baseline rotation        ", per(run(base, "")))
print("ML-only rotation         ", per(run(tranche(P, .2, 7), "")))
mlrk = P.rank(axis=1, pct=True)
print("Baseline+ML score (50/50)", per(run(tranche((base_score + mlrk) / 2, .2, 7), "")))
# ML as filter: keep baseline legs only where ML agrees with side
agree = (tranche(lc.diff(14), .2, 7))  # placeholder not used
bw = base.copy(); bw = bw.where(((bw > 0) & (mlrk > 0.5)) | ((bw < 0) & (mlrk < 0.5)), 0)
print("Baseline filtered by ML  ", per(run(bw, "")))
long_only_base = base.clip(lower=0)
print("Baseline long-leg only   ", per(run(long_only_base, "")))
