import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/cap")
from backend.capitulation.features import compute, FEATURES
ref = pd.read_pickle("parity_ref.pkl")
cache = {}
def load(s):
    if s not in cache:
        d = pd.read_csv(f"/home/claude/fl/all/{s}.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, unit="ms", utc=True)
        cache[s] = d.asfreq("5min")
    return cache[s]
btc = load("BTCUSDT").close
bad = {f: 0 for f in FEATURES}; n = 0
for _, r in ref.iterrows():
    d = load(r.sym); i = d.index.get_loc(r.t)
    sl = d.iloc[:i + 1]
    k = {x: sl[x].values.astype(float) for x in ("close", "qvol", "taker_buy_q", "trades")}
    m = {x: sl[x].values.astype(float) for x in ("oi", "oi_value", "ls_acc", "top_pos", "taker_ratio")}
    b = btc.reindex(sl.index).values.astype(float)
    book = dict(bp1=sl.book_p1.iat[-1], bm1=sl.book_m1.iat[-1], bp5=sl.book_p5.iat[-1], bm5=sl.book_m5.iat[-1])
    f = compute(k, m, b, sl.funding.iat[-1], book)
    n += 1
    for x in FEATURES:
        a, e = f[x], r[x]
        if (np.isnan(a) and np.isnan(e)) or (np.isfinite(a) and np.isfinite(e) and abs(a - e) <= 1e-6 * max(1, abs(e))):
            continue
        bad[x] += 1
        if bad[x] <= 2: print("MISMATCH", x, r.sym, r.t, a, e)
print("checked", n, "mismatches:", {k: v for k, v in bad.items() if v})
