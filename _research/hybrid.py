"""Unified bot test: capitulation RULE + AI on broad signals.
Candidates: |1h move| >= 3% OR 1h volume >= 3x normal (cooldown 1h per coin).
AI (gradient boosting) predicts 4h forward return from flow features; long if pred > k*cost, short if < -k*cost.
Train ONLY on discovery coins (walk-forward monthly); evaluate on exam coins never used for training or rule search.
One position per coin at a time, 4h time exit, costs 2*(fee+slip+0.05%)."""
import glob, os, numpy as np, pandas as pd, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
DISC = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ENAUSDT", "HYPEUSDT", "NEARUSDT", "SUIUSDT", "WLDUSDT", "ZECUSDT"]
EX1 = ["ADAUSDT", "AAVEUSDT", "APTUSDT", "ARBUSDT", "AVAXUSDT", "INJUSDT", "LINKUSDT", "ONDOUSDT", "TIAUSDT", "UNIUSDT"]
EX2 = ["1000PEPEUSDT", "ATOMUSDT", "BNBUSDT", "DOTUSDT", "FILUSDT", "LTCUSDT", "OPUSDT", "SEIUSDT", "STRKUSDT", "WIFUSDT"]
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"}
H = 48  # 4h in 5m bars

def load(s):
    d = pd.read_csv(f"/home/claude/fl/all/{s}.csv.gz", index_col=0)
    d.index = pd.to_datetime(d.index, unit="ms", utc=True)
    return d.asfreq("5min")

raw = {s: load(s) for s in DISC + EX1 + EX2}
btc = raw["BTCUSDT"].close
btc_r12 = btc / btc.shift(12) - 1; btc_r288 = btc / btc.shift(288) - 1
btc_fwd = btc.shift(-H) / btc - 1

def features(s, d):
    c = d.close; f = pd.DataFrame(index=d.index)
    f["r1h"] = c / c.shift(12) - 1
    f["r15m"] = c / c.shift(3) - 1
    f["r4h_prior"] = c.shift(12) / c.shift(60) - 1
    f["r24h_prior"] = c.shift(12) / c.shift(300) - 1
    vol = np.log(c).diff().rolling(2016).std() * np.sqrt(12)
    f["z1h"] = f.r1h / vol
    f["dist_7d_high"] = c / c.rolling(2016).max() - 1
    f["dist_7d_low"] = c / c.rolling(2016).min() - 1
    f["btc_1h"] = btc_r12.reindex(d.index); f["btc_24h"] = btc_r288.reindex(d.index)
    q1h = d.qvol.rolling(12).sum()
    f["vol_ratio"] = q1h / (d.qvol.rolling(2016).mean() * 12)
    f["taker_buy_1h"] = d.taker_buy_q.rolling(12).sum() / q1h
    f["taker_buy_15m"] = d.taker_buy_q.rolling(3).sum() / d.qvol.rolling(3).sum()
    f["trades_ratio"] = d.trades.rolling(12).sum() / (d.trades.rolling(2016).mean() * 12)
    f["oi_chg_1h"] = d.oi / d.oi.shift(12) - 1
    f["oi_chg_24h"] = d.oi.shift(12) / d.oi.shift(300) - 1
    f["oi_to_vol"] = d.oi_value / q1h
    f["ls_acc"] = d.ls_acc; f["ls_acc_chg_1h"] = d.ls_acc - d.ls_acc.shift(12)
    f["top_pos"] = d.top_pos; f["top_pos_chg_1h"] = d.top_pos - d.top_pos.shift(12)
    f["taker_ratio_1h"] = d.taker_ratio.rolling(12).mean()
    f["funding"] = d.funding
    bp1, bm1 = d.book_p1.abs(), d.book_m1.abs()
    f["book_imb_1"] = (bp1 - bm1) / (bp1 + bm1)
    f["book_thin_1"] = (bp1 + bm1) / q1h
    bp, bm = d["book_p0.2"].abs(), d["book_m0.2"].abs()
    f["book_imb_02"] = (bp - bm) / (bp + bm)
    f["book_thin_02"] = (bp + bm) / q1h
    f["book_slope"] = (d.book_p5.abs() + d.book_m5.abs()) / (bp1 + bm1)
    f["fwd"] = c.shift(-H) / c - 1
    f["fwd_btc"] = btc_fwd.reindex(d.index)
    lo = d.low.rolling(H).min().shift(-H)
    f["fwd_min"] = lo / c - 1      # for diagnostics (worst drawdown in 4h)
    return f

rows = []
for s, d in raw.items():
    f = features(s, d)
    cand = (f.r1h.abs() >= 0.03) | (f.vol_ratio >= 3)
    idx = np.flatnonzero(cand.values & f.fwd.notna().values)
    keep, last = [], -10**9
    for i in idx:
        if i - last >= 12 and i >= 2016:
            keep.append(i); last = i
    g = f.iloc[keep].copy(); g["sym"] = s; g["t"] = g.index
    g["cost"] = 2 * ((0.0007 if s in LIQ else 0.0012) + 0.0005)
    g["group"] = "DISC" if s in DISC else ("EX1" if s in EX1 else "EX2")
    rows.append(g.reset_index(drop=True))
E = pd.concat(rows, ignore_index=True).sort_values("t").reset_index(drop=True)
FEATS = [c for c in E.columns if c not in ("fwd", "fwd_btc", "fwd_min", "sym", "t", "cost", "group")]
FEATS = [c for c in FEATS if c not in ("book_imb_02", "book_thin_02")]
E[FEATS] = E[FEATS].replace([np.inf, -np.inf], np.nan).astype(float)
print("доля пропусков по признакам (>20%):", {c: round(E[c].isna().mean(), 2) for c in FEATS if E[c].isna().mean() > 0.2})
print(f"Кандидатов (широкие сигналы): {len(E)}  | DISC {sum(E.group=='DISC')}  EX1 {sum(E.group=='EX1')}  EX2 {sum(E.group=='EX2')}")

# ---------- capitulation RULE (frozen): dump>=5% & book_thin_1 in lowest third of PAST discovery dumps
dumps_disc = E[(E.group == "DISC") & (E.r1h <= -0.05)][["t", "book_thin_1"]].dropna()
def rule_flag(r):
    if r.r1h > -0.05 or not np.isfinite(r.book_thin_1): return False
    past = dumps_disc[dumps_disc.t < r.t - pd.Timedelta(hours=1)].book_thin_1
    return len(past) >= 100 and r.book_thin_1 <= past.quantile(1 / 3)
E["rule"] = E.apply(rule_flag, axis=1)

# ---------- AI walk-forward: train on DISC rows before month m
months = pd.date_range(pd.Timestamp("2024-01-01", tz="UTC"), E.t.max(), freq="MS")
E["pred"] = np.nan
for i, m in enumerate(months):
    nxt = months[i + 1] if i + 1 < len(months) else E.t.max() + pd.Timedelta(days=1)
    tr = (E.group == "DISC") & (E.t < m - pd.Timedelta(hours=5))
    te = (E.t >= m) & (E.t < nxt)
    y = E.loc[tr, "fwd"].clip(-0.2, 0.2)
    mdl = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.03, max_depth=4, min_samples_leaf=150,
                                        l2_regularization=5, random_state=0).fit(E.loc[tr, FEATS], y)
    E.loc[te, "pred"] = mdl.predict(E.loc[te, FEATS])
T = E[E.pred.notna()].copy()
print(f"Период проверки: {T.t.min().date()} .. {T.t.max().date()}")

def simulate(T, side_fn, label):
    """side_fn(row)-> +1/-1/0; one open position per coin; returns trades frame."""
    out = []
    for s, g in T.groupby("sym"):
        busy = pd.Timestamp(0, tz="UTC")
        for _, r in g.iterrows():
            if r.t < busy: continue
            side = side_fn(r)
            if side == 0: continue
            out.append(dict(sym=s, t=r.t, group=r.group, side=side, src=r.get("src", ""),
                            net=side * r.fwd - r.cost, hnet=side * (r.fwd - r.fwd_btc) - r.cost))
            busy = r.t + pd.Timedelta(hours=4)
    return pd.DataFrame(out)

def report(S, label):
    for grp in ["DISC", "EX1", "EX2", "EX1+EX2"]:
        x = S[S.group.isin(["EX1", "EX2"])] if grp == "EX1+EX2" else S[S.group == grp]
        if len(x) == 0: continue
        y = x.t.dt.year
        yrs = " ".join(f"{k}:{x.net[y == k].mean()*100:+.2f}" for k in sorted(y.unique()))
        days = x.groupby(x.t.dt.date).net.sum()
        share = days.nlargest(5).sum() / x.net.sum() if x.net.sum() > 0 else np.nan
        cp = (x.groupby("sym").net.sum() > 0).sum()
        print(f"  {label:34s} {grp:7s} n={len(x):5d} net {x.net.mean()*100:+.2f}% med {x.net.median()*100:+.2f}% win {(x.net>0).mean():.0%} "
              f"hedged {x.hnet.mean()*100:+.2f}% SUM {x.net.sum()*100:+7.0f}% | монет+ {cp}/{x.sym.nunique()} | top5дней {share:.0%} | {yrs}")

print("\n=== 1. Только правило «капитуляция»")
R = simulate(T, lambda r: 1 if r.rule else 0, "rule"); report(R, "правило")
for k in [1.0, 1.5, 2.0, 3.0]:
    print(f"\n=== 2. Только ИИ, порог {k}× издержек")
    A = simulate(T, lambda r, k=k: 1 if r.pred > k * r.cost else (-1 if r.pred < -k * r.cost else 0), "ai")
    report(A, f"ИИ k={k}")
    print(f"  лонгов {int((A.side>0).sum())}, шортов {int((A.side<0).sum())}")
    U = simulate(T, lambda r, k=k: 1 if r.rule else (1 if r.pred > k * r.cost else (-1 if r.pred < -k * r.cost else 0)), "unified")
    report(U, f"ЕДИНЫЙ (правило+ИИ) k={k}")
    F = simulate(T, lambda r, k=k: 1 if (r.rule and r.pred > 0) else 0, "filter")
    report(F, f"правило, ИИ как фильтр (pred>0)")
print(f"\nСвязь прогноза ИИ с результатом (ранговая), экзамен-монеты: {T[T.group!='DISC'].pred.corr(T[T.group!='DISC'].fwd, method='spearman'):+.3f}; обучающие: {T[T.group=='DISC'].pred.corr(T[T.group=='DISC'].fwd, method='spearman'):+.3f}")
T.to_pickle("/home/claude/fl/hybrid_T.pkl")
