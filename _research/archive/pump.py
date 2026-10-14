"""After a 1h move of >= X% (pump or dump): fade (pullback) vs follow (breakout), and 'dip-buy' entry.
15m bars, 38 coins, 12.2023-10.2026. Exits: TP / SL / time limit, simulated on 15m high/low (SL first if both in one bar)."""
import pandas as pd, numpy as np, itertools, warnings
warnings.filterwarnings("ignore")
c = pd.read_pickle("c15.pkl"); h = pd.read_pickle("h15.pkl"); l = pd.read_pickle("l15.pkl")
START = pd.Timestamp("2023-12-01", tz="UTC")
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
EXTRA = 0.0005                       # extra slippage during violent moves, per side
Y = [pd.Timestamp(x, tz="UTC") for x in ["2023-12-01", "2024-10-11", "2025-10-11", "2027-01-01"]]
C, H, L = c.values, h.values, l.values
T = c.index
ret1h = (c / c.shift(4) - 1).values

def events(thr):
    ev = []
    for j, s in enumerate(c.columns):
        last = -10**9
        r = ret1h[:, j]
        idx = np.flatnonzero(np.abs(np.nan_to_num(r)) >= thr)
        for i in idx:
            if i - last < 16 or T[i] < START or i + 49 >= len(T): continue   # 4h cooldown per coin
            last = i
            ev.append((j, i, 1 if r[i] > 0 else -1))
    return ev

def simulate(j, i, d, tp, sl, hold):
    """position direction d entered at close of bar i; returns net-of-price return (before costs)."""
    p0 = C[i, j]
    for k in range(i + 1, min(i + 1 + hold, len(T))):
        hi, lo = H[k, j], L[k, j]
        if not (np.isfinite(hi) and np.isfinite(lo)): continue
        adverse = (p0 - lo) / p0 if d > 0 else (hi - p0) / p0
        favor = (hi - p0) / p0 if d > 0 else (p0 - lo) / p0
        if adverse >= sl: return -sl
        if favor >= tp: return tp
    k = min(i + hold, len(T) - 1)
    return d * (C[k, j] / p0 - 1)

rows = []
TP = [0.01, 0.02, 0.03, 0.05]; SL = [0.01, 0.02, 0.03]; HOLD = {"1h": 4, "4h": 16, "12h": 48}
for thr in [0.03, 0.05, 0.08]:
    ev = events(thr)
    for mode in ["FADE (откат)", "FOLLOW (пробой)"]:
        for (tp, sl, (hn, hold)) in itertools.product(TP, SL, HOLD.items()):
            res = []
            for j, i, mv in ev:
                d = -mv if mode.startswith("FADE") else mv
                g = simulate(j, i, d, tp, sl, hold)
                cost = 2 * ((0.0007 if c.columns[j] in LIQ else 0.0012) + EXTRA)
                res.append((T[i], c.columns[j], mv, g - cost))
            df = pd.DataFrame(res, columns=["t", "sym", "move", "net"])
            yr = [df.net[(df.t >= Y[a]) & (df.t < Y[a + 1])].mean() for a in range(3)]
            per_coin = df.groupby("sym").net.sum().sort_values()
            rows.append(dict(thr=thr, mode=mode, tp=tp, sl=sl, hold=hn, n=len(df), per_day=len(df) / 1040,
                             net=df.net.mean(), win=(df.net > 0).mean(), y1=yr[0], y2=yr[1], y3=yr[2],
                             pump_only=df.net[df.move > 0].mean(), dump_only=df.net[df.move < 0].mean(),
                             wo_best3=df.net[~df.sym.isin(per_coin.tail(3).index)].mean()))
R = pd.DataFrame(rows)
R.to_csv("pump_results.csv", index=False)
pd.set_option("display.width", 250)
for thr in [0.03, 0.05, 0.08]:
    for mode in R["mode"].unique():
        g = R[(R.thr == thr) & (R["mode"] == mode)]
        b = g.sort_values("net").iloc[-1]
        print(f"move>={thr:.0%} {mode:16s} events={int(b.n)} ({b.per_day:.1f}/day) | grid positive {(g.net>0).mean():.0%} "
              f"| median net {g.net.median()*100:+.2f}% | BEST tp{b.tp:.0%}/sl{b.sl:.0%}/{b.hold}: net {b.net*100:+.2f}% win {b.win:.0%} "
              f"yrs {b.y1*100:+.2f}/{b.y2*100:+.2f}/{b.y3*100:+.2f} pumps {b.pump_only*100:+.2f} dumps {b.dump_only*100:+.2f} w/o best3 {b.wo_best3*100:+.2f}")
