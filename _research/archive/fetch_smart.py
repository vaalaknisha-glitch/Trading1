"""Fast fetch for capit_wide: 5m klines (monthly+daily) and bookDepth ONLY on days with a >=5% 1h dump.
Writes flow5m2/SYM.csv.gz (ts, low, close, qvol, book_m1, book_p1). Resumable; stops after a time budget."""
import sys, os, time, io, csv, zipfile, gzip, concurrent.futures as cf, urllib.request, urllib.error
from datetime import date, timedelta
import numpy as np, pandas as pd
R = os.path.expanduser("~/mnt/Trading/_research"); OUT = f"{R}/flow5m2"; F = "https://data.binance.vision/"
os.makedirs(OUT, exist_ok=True)
def get(key):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(F + key, headers={"User-Agent": "TradeGuard-research/1.0"}), timeout=60) as r:
                data = r.read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                rows = list(csv.reader(io.StringIO(z.read(z.namelist()[0]).decode())))
            return [r for r in rows if r and (r[0][:1].isdigit())]
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except Exception: pass
        time.sleep(1.5 * 2 ** k)
    raise RuntimeError(key)
def ms(v):
    x = int(float(v)) if v.replace(".", "").isdigit() else int(pd.Timestamp(v[:19], tz="UTC").value // 10**6)
    return x // 1000 if x > 10**14 else x
def months():
    d = date(2025, 10, 1); out = []
    while d < date(2026, 10, 1): out.append(d.strftime("%Y-%m")); d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    return out
def coin(s, pool):
    keys = [f"data/futures/um/monthly/klines/{s}/5m/{s}-5m-{m}.zip" for m in months()]
    d = date(2026, 10, 1)
    while d < date.today(): keys.append(f"data/futures/um/daily/klines/{s}/5m/{s}-5m-{d}.zip"); d += timedelta(days=1)
    rows = [r for rs in pool.map(get, keys) if rs for r in rs]
    if not rows: return 0, 0
    k = pd.DataFrame([(ms(r[0]), float(r[3]), float(r[4]), float(r[7])) for r in rows], columns=["ts", "low", "close", "qvol"])
    k = k.drop_duplicates("ts").sort_values("ts").set_index("ts")
    r1h = k.close / k.close.shift(12) - 1
    days = sorted({str(pd.Timestamp(t, unit="ms").date()) for t in k.index[(r1h <= -0.05).values]})
    bk = [f"data/futures/um/daily/bookDepth/{s}/{s}-bookDepth-{dd}.zip" for dd in days]
    snap = {}
    for rs in pool.map(get, bk):
        for r in rs or []:
            p = float(r[1])
            if p in (-1.0, 1.0): snap.setdefault(ms(r[0]) // 300000 * 300000, {})[p] = float(r[3])
    k["book_m1"] = pd.Series({t: v.get(-1.0, np.nan) for t, v in snap.items()}, dtype=float)
    k["book_p1"] = pd.Series({t: v.get(1.0, np.nan) for t, v in snap.items()}, dtype=float)
    k.to_csv(f"{OUT}/{s}.csv.gz.tmp", compression="gzip"); os.replace(f"{OUT}/{s}.csv.gz.tmp", f"{OUT}/{s}.csv.gz")
    return len(k), len(days)
if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150; t0 = time.time()
    syms = [x for x in open(f"{R}/capit_coins2.txt").read().strip().split(",") if not os.path.exists(f"{OUT}/{x}.csv.gz")]
    print("todo", len(syms), flush=True)
    with cf.ThreadPoolExecutor(24) as pool, cf.ThreadPoolExecutor(4) as outer:
        futs = {}
        for s in syms:
            futs[outer.submit(coin, s, pool)] = s
        for f in cf.as_completed(futs):
            try: print(futs[f], f.result(), round(time.time() - t0), flush=True)
            except Exception as e: print(futs[f], "ERR", e, flush=True)
            if time.time() - t0 > budget:
                for g in futs: g.cancel()
                break
