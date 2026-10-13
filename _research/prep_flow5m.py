"""Build per-coin 5-minute research table from binance_flow (klines_1m + metrics + bookDepth + funding)."""
import sys, glob, os
import pandas as pd, numpy as np
BASE = os.path.expanduser("~/mnt/Trading/_research/binance_flow")
OUT = os.path.expanduser("~/mnt/Trading/_research/flow5m")
def rd(kind, s):
    fs = sorted(glob.glob(f"{BASE}/{kind}/{s}/*.csv.gz"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None
import time
for s in sys.argv[1:]:
    T0=time.time()
    k = rd("klines_1m", s); k.index = pd.to_datetime(k.ts, unit="ms", utc=True)
    b5 = pd.DataFrame({"open": k.open.resample("5min").first(), "high": k.high.resample("5min").max(),
                       "low": k.low.resample("5min").min(), "close": k.close.resample("5min").last(),
                       "qvol": k.quote_volume.resample("5min").sum(), "taker_buy_q": k.taker_buy_quote.resample("5min").sum(),
                       "trades": k.trades.resample("5min").sum()})
    print("k",round(time.time()-T0),flush=True)
    m = rd("metrics", s)
    if m is not None:
        m.index = pd.DatetimeIndex(pd.to_datetime(m.ts, unit="ms", utc=True)).floor("5min")
        m = m[~m.index.duplicated(keep="last")].drop(columns="ts")
        b5 = b5.join(m.rename(columns={"open_interest": "oi", "open_interest_value": "oi_value", "top_trader_ls_ratio_accounts": "top_acc",
                                       "top_trader_ls_ratio_positions": "top_pos", "ls_ratio_accounts": "ls_acc", "taker_buy_sell_vol_ratio": "taker_ratio"}))
    print("m",round(time.time()-T0),flush=True)
    bd = rd("bookDepth", s)
    if bd is not None and len(bd):
        bd = bd[bd.pct.isin([-0.2, 0.2, -1.0, 1.0, -2.0, 2.0, -5.0, 5.0])]
        w = bd.pivot_table(index="ts", columns="pct", values="notional", aggfunc="last")
        w.columns = [f"book_{'m' if c < 0 else 'p'}{abs(c):g}" for c in w.columns]
        w.index = pd.DatetimeIndex(pd.to_datetime(w.index, unit="ms", utc=True)).floor("5min")
        b5 = b5.join(w[~w.index.duplicated(keep="last")])
    print("b",round(time.time()-T0),flush=True)
    f = rd("funding", s)
    if f is not None:
        f.index = pd.to_datetime(f.ts, unit="ms", utc=True)
        b5["funding"] = f.funding_rate.reindex(b5.index.union(f.index)).ffill().reindex(b5.index)
    print("f",round(time.time()-T0),flush=True)
    b5 = b5.dropna(subset=["close"])
    b5.index = (b5.index.astype("int64") // 10**6)
    b5.index.name = "ts"
    b5.to_csv(f"{OUT}/{s}.csv.gz", float_format="%.7g")
    print(s, len(b5), "rows", b5.columns.tolist() if s == sys.argv[1] else "", flush=True)
