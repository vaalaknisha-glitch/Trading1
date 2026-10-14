import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
c15 = pd.read_pickle("c15.pkl"); t15 = pd.read_pickle("t15.pkl")
START = pd.Timestamp("2023-12-01", tz="UTC")
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
side_cost = {s: (0.0007 if s in LIQ else 0.0012) for s in c15.columns}
MAKER_SIDE = 0.0003

def events(bar="1h", look=1, z_thr=3.0, horizons=(1, 2, 4, 8), vol_spike=None):
    c = c15.resample(bar).last(); tv = t15.resample(bar).sum()
    lc = np.log(c); r = lc.diff(look)
    mkt = r.median(axis=1)
    rel = r.sub(mkt, axis=0)                                # move relative to the market
    sd = lc.diff().sub(lc.diff().median(axis=1), axis=0).rolling(24 * 7 if bar == "1h" else 96 * 7).std() * np.sqrt(look)
    z = rel / sd
    age = c.notna().cumsum()
    ok = (age > 24 * 30 * (4 if bar == "15min" else 1)) & c.notna()
    trig = (z.abs() >= z_thr) & ok
    if vol_spike:
        tz_ = np.log1p(tv); vz = (tz_ - tz_.rolling(24 * 7).mean()) / tz_.rolling(24 * 7).std()
        trig &= vz >= vol_spike
    out = []
    for s in c.columns:
        idx = np.flatnonzero(trig[s].values)
        last = -10**9
        for i in idx:
            if i - last < max(horizons): continue          # one event per coin per window
            if c.index[i] < START: continue
            last = i
            d = -np.sign(z[s].iat[i])                       # fade direction
            p0 = c[s].iat[i]
            row = dict(sym=s, t=c.index[i], z=z[s].iat[i], dir=d)
            for H in horizons:
                if i + H < len(c):
                    row[f"h{H}"] = d * np.log(c[s].iat[i + H] / p0)
            out.append(row)
    return pd.DataFrame(out)

def summarize(df, label, horizons=(1, 2, 4, 8)):
    lines = []
    for H in horizons:
        x = df[f"h{H}"].dropna()
        if len(x) < 50: continue
        tc = df.loc[x.index, "sym"].map(side_cost) * 2
        fade_t = (x - tc); fade_m = x - 2 * MAKER_SIDE
        foll_t = (-x - tc); foll_m = -x - 2 * MAKER_SIDE
        yrs = df.loc[x.index, "t"]
        def by_year(v): return "/".join(f"{v[(yrs >= a) & (yrs < b)].mean()*1e4:+.0f}" for a, b in
                                         [(START, pd.Timestamp('2024-10-11', tz='UTC')), (pd.Timestamp('2024-10-11', tz='UTC'), pd.Timestamp('2025-10-11', tz='UTC')), (pd.Timestamp('2025-10-11', tz='UTC'), pd.Timestamp('2027-01-01', tz='UTC'))])
        lines.append(f"{label:38s} H={H:<2d} n={len(x):5d} ({len(x)/1040:.1f}/day) gross fade {x.mean()*1e4:+6.1f}bp | "
                     f"FADE net taker {fade_t.mean()*1e4:+6.1f} maker {fade_m.mean()*1e4:+6.1f} [yrs {by_year(fade_m)}] | "
                     f"FOLLOW net taker {foll_t.mean()*1e4:+6.1f} maker {foll_m.mean()*1e4:+6.1f} [yrs {by_year(foll_m)}]")
    print("\n".join(lines))

for bar, look, zs in [("1h", 1, [2.5, 3, 4, 5]), ("1h", 4, [3, 4]), ("15min", 1, [3, 4, 5])]:
    hz = (1, 2, 4, 8) if bar == "1h" else (2, 4, 8, 16)
    for zt in zs:
        df = events(bar, look, zt, hz)
        summarize(df, f"{bar} look{look} |z|>={zt}", hz)
    print()
print("With volume spike (vol z >= 2):")
for zt in [3, 4]:
    df = events("1h", 1, zt, (1, 2, 4, 8), vol_spike=2)
    summarize(df, f"1h look1 |z|>={zt} +volspike")
