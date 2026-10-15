"""Wide check of the FROZEN live capitulation rule on 100 coins it never saw (Oct 2025+).
Rule (identical to the live bot): r1h <= -5% and (book_m1+book_p1)/qvol_1h <= frozen threshold -> long, exit after 4h.
Usage: python3 capit_wide.py prep SYM...   (build 5m table into flow5m2/)
       python3 capit_wide.py test          (evaluate new coins + the 31 old coins over the same period)"""
import sys, os, glob, json
import numpy as np, pandas as pd
R = os.path.expanduser("~/mnt/Trading/_research")
BASE, OUT2, OLD = f"{R}/binance_flow", f"{R}/flow5m2", f"{R}/flow5m"
THR = json.load(open(os.path.expanduser("~/mnt/Trading/TradeGuard/backend/capitulation/rule_frozen.json")))
START = pd.Timestamp("2025-10-01", tz="UTC")

def rd(kind, s, cols):
    fs = sorted(glob.glob(f"{BASE}/{kind}/{s}/*.csv.gz"))
    fs = [f for f in fs if os.path.basename(f)[:7] >= "2025-10"]
    return pd.concat([pd.read_csv(f, usecols=cols) for f in fs], ignore_index=True) if fs else None

def prep(s):
    k = rd("klines_1m", s, ["ts", "low", "close", "quote_volume"])
    bd = rd("bookDepth", s, ["ts", "pct", "notional"])
    if k is None or bd is None or not len(bd): return None
    k.index = pd.to_datetime(k.ts, unit="ms", utc=True)
    b5 = pd.DataFrame({"low": k.low.resample("5min").min(), "close": k.close.resample("5min").last(),
                       "qvol": k.quote_volume.resample("5min").sum()})
    bd = bd[bd.pct.isin([-1.0, 1.0])]
    w = bd.pivot_table(index="ts", columns="pct", values="notional", aggfunc="last")
    w.columns = ["book_m1" if c < 0 else "book_p1" for c in w.columns]
    w.index = pd.DatetimeIndex(pd.to_datetime(w.index, unit="ms", utc=True)).floor("5min")
    b5 = b5.join(w[~w.index.duplicated(keep="last")]).dropna(subset=["close"])
    b5.index = b5.index.astype("int64") // 10**6; b5.index.name = "ts"
    os.makedirs(OUT2, exist_ok=True); b5.to_csv(f"{OUT2}/{s}.csv.gz"); return len(b5)

def load(f):
    x = pd.read_csv(f, index_col=0, usecols=["ts", "low", "close", "qvol", "book_m1", "book_p1"])
    x.index = pd.to_datetime(x.index, unit="ms", utc=True); return x[x.index >= START - pd.Timedelta(days=2)].asfreq("5min")

def events(name, d, cost, hold=48, cool=48):
    c = d.close.values; r = (d.close / d.close.shift(12) - 1).values
    thin = ((d.book_p1.abs() + d.book_m1.abs()) / d.qvol.rolling(12).sum()).values
    out, last = [], -10**9
    for i in np.flatnonzero(np.nan_to_num(r) <= -0.05):
        if i - last < cool or i + hold >= len(c) or d.index[i] < START: continue
        last = i; p0, p1 = c[i], c[i + hold]
        if not (np.isfinite(p0) and np.isfinite(p1)): continue
        out.append(dict(sym=name, t=d.index[i], thin=thin[i], move=r[i], net=p1 / p0 - 1 - cost))
    return out

def show(lab, S):
    if len(S) == 0: print(f"{lab:44s} нет сделок"); return
    m = S.groupby(S.t.dt.to_period("M")).net.agg(["mean", "size"])
    days = S.groupby(S.t.dt.date).net.sum().sort_values()
    share = days.tail(3).sum() / S.net.sum() if S.net.sum() > 0 else float("nan")
    print(f"{lab:44s} n={len(S):4d} avg {S.net.mean()*100:+.2f}% med {S.net.median()*100:+.2f}% win {(S.net>0).mean():.0%} "
          f"worst {S.net.min()*100:+.1f}% coins {S.sym.nunique()} days {S.t.dt.date.nunique()} top3days={share:.0%}")
    print("   by month:", " ".join(f"{str(p)[2:]}:{v['mean']*100:+.1f}({int(v['size'])})" for p, v in m.iterrows()))

if __name__ == "__main__":
    if sys.argv[1] == "prep":
        for s in sys.argv[2:]:
            if os.path.exists(f"{OUT2}/{s}.csv.gz"): continue
            print(s, prep(s), flush=True)
    else:
        thr = THR["book_thin_1_threshold"]
        new = [e for f in sorted(glob.glob(f"{OUT2}/*.csv.gz")) for e in events(os.path.basename(f)[:-7], load(f), 2 * (0.0012 + 0.0005))]
        old = [e for f in sorted(glob.glob(f"{OLD}/*.csv.gz")) if "BTCUSDT" not in f
               for e in events(os.path.basename(f)[:-7], load(f), 2 * (0.0007 + 0.0005))]
        for lab, ev in (("NEW coins", new), ("OLD 31 coins (same period)", old)):
            E = pd.DataFrame(ev)
            if not len(E): print(lab, "нет событий"); continue
            show(f"{lab}: все падения >=5%", E)
            show(f"{lab}: ПРАВИЛО (тонкий стакан)", E[E.thin <= thr])
            show(f"{lab}: толстый стакан", E[E.thin > thr])
        print("threshold", thr)
