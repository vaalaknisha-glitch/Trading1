"""Robustness of 'long after 1h dump with thin book (capitulation)'."""
import numpy as np, pandas as pd, glob, os, sys, warnings
warnings.filterwarnings("ignore")
D = "/home/claude/fl/data"
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
coins = {}
for f in sorted(glob.glob(f"{D}/*.csv.gz")):
    d = pd.read_csv(f, index_col=0, usecols=["ts", "high", "low", "close", "qvol", "book_m1", "book_p1"])
    d.index = pd.to_datetime(d.index, unit="ms", utc=True); coins[os.path.basename(f)[:-7]] = d.asfreq("5min")
btc = coins["BTCUSDT"].close
START = pd.Timestamp("2023-02-01", tz="UTC")

def events(thr=0.05, q=1/3, delay=0, hold=48, sl=None, cool=48, warm_months=12):
    """Threshold for 'thin' = q-quantile of book_thin among PAST dumps (expanding, all coins)."""
    ev = []
    for s, d in coins.items():
        c = d.close.values; r = (d.close / d.close.shift(12) - 1).values
        thin = ((d.book_p1.abs() + d.book_m1.abs()) / d.qvol.rolling(12).sum()).values
        lo = d.low.values; b = btc.reindex(d.index).values
        last = -10**9
        for i in np.flatnonzero(np.nan_to_num(r) <= -thr):
            if i - last < cool or i + delay + hold + 1 >= len(c) or d.index[i] < START: continue
            last = i
            e = i + delay; p0 = c[e]
            if not np.isfinite(p0): continue
            out = c[e + hold] / p0 - 1; reason = "time"
            if sl:
                for k in range(e + 1, e + hold + 1):
                    if lo[k] <= p0 * (1 - sl): out = -sl; reason = "sl"; break
            hb = b[e + hold] / b[e] - 1 if np.isfinite(b[e + hold]) and np.isfinite(b[e]) else 0
            cost = 2 * ((0.0007 if s in LIQ else 0.0012) + 0.0005)
            ev.append(dict(sym=s, t=d.index[i], thin=thin[i], move=r[i], net=out - cost, hnet=out - hb - cost, reason=reason))
    E = pd.DataFrame(ev).sort_values("t").reset_index(drop=True)
    sel = []
    for j, row in E.iterrows():
        past = E.loc[:j - 1]
        past = past[past.t < row.t - pd.Timedelta(hours=1)]
        if len(past) < 100 or not np.isfinite(row.thin): continue
        if row.thin <= past.thin.quantile(q): sel.append(j)
    return E, E.loc[sel]

def show(lab, S):
    if len(S) == 0: print(f"{lab:48s} нет сделок"); return
    y = S.t.dt.year
    yrs = " ".join(f"{k}:{S.net[y == k].mean()*100:+.2f}({(y == k).sum()})" for k in sorted(y.unique()))
    days = S.groupby(S.t.dt.date).net.sum().sort_values()
    top_days_share = days.tail(5).sum() / S.net.sum() if S.net.sum() > 0 else np.nan
    print(f"{lab:48s} n={len(S):4d} net {S.net.mean()*100:+.2f}% med {S.net.median()*100:+.2f}% win {(S.net>0).mean():.0%} "
          f"hedged {S.hnet.mean()*100:+.2f}% | worst {S.net.min()*100:+.1f}% | 5 best days = {top_days_share:.0%} of profit | days {S.t.dt.date.nunique()} | {yrs}")
    return S

E, S = events()
B = show("BASE dump>=5% thin<=1/3, 4h", S)
print("  by coin:", S.groupby("sym").net.agg(["count", "mean"]).assign(mean=lambda x: (x["mean"]*100).round(2)).to_dict("index"))
D_ = S.groupby(S.t.dt.date).net.agg(["count", "sum"]).sort_values("sum")
print("  top 5 days:", [(str(k), int(v["count"]), round(v["sum"]*100, 1)) for k, v in D_.tail(5).iterrows()])
print("  worst 3 days:", [(str(k), int(v["count"]), round(v["sum"]*100, 1)) for k, v in D_.head(3).iterrows()])
one_per_day = S.groupby(S.t.dt.date).head(1)
show("  only first event per day", one_per_day)
show("  excluding 5 best days", S[~S.t.dt.date.isin(D_.tail(5).index)])
show("ALL dumps>=5% (no book filter), 4h", E[E.t >= S.t.min()])
show("thick-book dumps (rest), 4h", E[(E.t >= S.t.min()) & ~E.index.isin(S.index)])
print("\n-- parameter neighbourhood --")
for thr in [0.04, 0.05, 0.06, 0.08]:
    for q in [0.25, 1/3, 0.5]:
        show(f"dump>={thr:.0%} q={q:.2f} 4h", events(thr=thr, q=q)[1])
print("\n-- execution / exits --")
for dl in [1, 3, 6]:
    show(f"entry delayed {5*dl} min", events(delay=dl)[1])
for hold in [12, 24, 144]:
    show(f"hold {hold*5//60}h", events(hold=hold)[1])
for sl in [0.03, 0.05, 0.08]:
    show(f"stop-loss {sl:.0%}, 4h", events(sl=sl)[1])
