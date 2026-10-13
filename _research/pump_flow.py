"""Pumps/dumps with FLOW context (Binance archive, 5m). Does the flow at the trigger separate
continuation from pullback?  All features are known at the trigger bar close (causal)."""
import glob, os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Trading/_research/flow5m"
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
EXTRA = 0.0005

def load(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, unit="ms", utc=True)
    return df.asfreq("5min")

files = sorted(glob.glob(f"{D}/*.csv.gz"))
coins = {os.path.basename(f).split(".")[0]: load(f) for f in files}
btc = coins["BTCUSDT"].close
rows = []
for s, d in coins.items():
    c = d.close
    r12 = c / c.shift(12) - 1
    f = pd.DataFrame(index=d.index)
    f["move"] = r12
    f["prior24h"] = c.shift(12) / c.shift(12 + 288) - 1                       # trend before the move
    f["dist_7d_high"] = c / c.rolling(2016).max() - 1
    f["btc_1h"] = (btc / btc.shift(12) - 1).reindex(d.index)
    f["vol_ratio"] = d.qvol.rolling(12).sum() / (d.qvol.rolling(2016).mean() * 12)
    f["taker_buy_share_1h"] = d.taker_buy_q.rolling(12).sum() / d.qvol.rolling(12).sum()
    f["taker_buy_share_last15m"] = d.taker_buy_q.rolling(3).sum() / d.qvol.rolling(3).sum()
    if "oi" in d:
        f["oi_chg_1h"] = d.oi / d.oi.shift(12) - 1
        f["oi_chg_24h"] = d.oi.shift(12) / d.oi.shift(12 + 288) - 1
        f["ls_acc"] = d.ls_acc
        f["ls_acc_chg_1h"] = d.ls_acc - d.ls_acc.shift(12)
        f["top_pos"] = d.top_pos
        f["taker_ratio_1h"] = d.taker_ratio.rolling(12).mean()
    if "funding" in d:
        f["funding"] = d.funding
    if "book_p1" in d:
        bp1, bm1 = d.book_p1.abs(), d.book_m1.abs()
        f["book_imb_1pct"] = (bp1 - bm1) / (bp1 + bm1)
        f["book_thin_1pct"] = (bp1 + bm1) / d.qvol.rolling(12).sum()
        bp, bm = d["book_p0.2"].abs(), d["book_m0.2"].abs()
        f["book_imb_0.2pct"] = (bp - bm) / (bp + bm)
    # outcomes in the direction of the move (positive = continuation)
    for hn, h in [("1h", 12), ("4h", 48), ("12h", 144)]:
        f[f"fwd_{hn}"] = c.shift(-h) / c - 1
    hi = d.high.values; lo = d.low.values; cv = c.values
    idx = np.flatnonzero(np.abs(np.nan_to_num(r12.values)) >= THR)
    last = -10**9
    for i in idx:
        if i - last < 48 or i + 145 >= len(d) or i < 2016: continue
        last = i
        row = f.iloc[i].to_dict(); row.update(sym=s, t=d.index[i])
        dirn = 1 if r12.iat[i] > 0 else -1
        row["dir"] = dirn
        for hn in ["1h", "4h", "12h"]:
            row[f"cont_{hn}"] = dirn * row[f"fwd_{hn}"]
        # fade trade TP3/SL3/4h and follow trade TP3/SL3/4h (5m high/low, SL first)
        cost = 2 * ((0.0007 if s in LIQ else 0.0012) + EXTRA)
        for name, d2 in [("fade", -dirn), ("follow", dirn)]:
            p0 = cv[i]; res = None
            for k in range(i + 1, i + 49):
                adv = (p0 - lo[k]) / p0 if d2 > 0 else (hi[k] - p0) / p0
                fav = (hi[k] - p0) / p0 if d2 > 0 else (p0 - lo[k]) / p0
                if adv >= 0.03: res = -0.03; break
                if fav >= 0.03: res = 0.03; break
            if res is None: res = d2 * (cv[i + 48] / p0 - 1)
            row[f"{name}_net"] = res - cost
        rows.append(row)
E = pd.DataFrame(rows)
E.to_pickle(f"/home/claude/fl/events_{int(THR*100)}.pkl")
Y = lambda t: np.where(t < pd.Timestamp("2024-07-01", tz="UTC"), "A", np.where(t < pd.Timestamp("2025-07-01", tz="UTC"), "B", "C"))
E["per"] = Y(E.t)
print(f"Событий |1ч| >= {THR:.0%}: {len(E)} (пампов {(E.dir>0).sum()}, дампов {(E.dir<0).sum()}), монет {E.sym.nunique()}, период {E.t.min().date()}..{E.t.max().date()}")
print(f"В среднем продолжение за 4ч: {E.cont_4h.mean()*100:+.2f}%  | сделка 'откат' TP3/SL3/4ч: {E.fade_net.mean()*100:+.2f}%  'пробой': {E.follow_net.mean()*100:+.2f}%")
feats = [c for c in E.columns if c not in ("sym", "t", "dir", "per", "move") and not c.startswith(("fwd_", "cont_", "fade_", "follow_"))]
print("\nКак признак потока делит события (по третям признака): продолжение за 4ч, % | по периодам A/B/C для крайних третей")
out = []
for side, g in [("ПАМПЫ", E[E.dir > 0]), ("ДАМПЫ", E[E.dir < 0])]:
    for ft in feats:
        x = g[[ft, "cont_4h", "per", "fade_net", "follow_net"]].dropna()
        if len(x) < 60: continue
        q = pd.qcut(x[ft].rank(method="first"), 3, labels=["low", "mid", "high"])
        m = x.groupby(q).cont_4h.mean() * 100
        spread = m["high"] - m["low"]
        per_lo = x[q == "low"].groupby("per").cont_4h.mean() * 100
        per_hi = x[q == "high"].groupby("per").cont_4h.mean() * 100
        consistent = all((per_hi.get(p, np.nan) - per_lo.get(p, np.nan)) * np.sign(spread) > 0 for p in "ABC")
        best_trade = max(x[q == "high"].fade_net.mean(), x[q == "high"].follow_net.mean(), x[q == "low"].fade_net.mean(), x[q == "low"].follow_net.mean()) * 100
        out.append(dict(side=side, feature=ft, n=len(x), low=m["low"], mid=m["mid"], high=m["high"], spread=spread,
                        consistent_ABC=consistent, best_trade_in_extreme_third=best_trade))
O = pd.DataFrame(out).sort_values("spread", key=abs, ascending=False)
pd.set_option("display.width", 250)
print(O.round(2).to_string(index=False))
