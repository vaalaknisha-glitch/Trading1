"""EXAM: frozen 'capitulation' rule on 10 coins never used when the rule was found.
Thin-book threshold: (A) from TRAIN coins' past dumps only (frozen calibration), (B) from the exam coins' own past."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import capit as C
def build(d):
    import glob, os
    out = {}
    for f in sorted(glob.glob(f"{d}/*.csv.gz")):
        x = pd.read_csv(f, index_col=0, usecols=["ts", "high", "low", "close", "qvol", "book_m1", "book_p1"])
        x.index = pd.to_datetime(x.index, unit="ms", utc=True); out[os.path.basename(f)[:-7]] = x.asfreq("5min")
    return out
train = C.coins                          # 11 coins of the discovery set
hold = build("/home/claude/fl/hold")
C.btc = train["BTCUSDT"].close
def all_dumps(coins, **kw):
    C.coins = coins
    E, _ = C.events(**kw); return E
for hold_h in [48, 144]:
    for thr in [0.05, 0.04, 0.06]:
        Etr = all_dumps(train, thr=thr, hold=hold_h)
        Eh = all_dumps({k: v for k, v in hold.items() if k != "BTCUSDT"}, thr=thr, hold=hold_h)
        # (A) frozen threshold from train past
        selA = [j for j, r in Eh.iterrows()
                if np.isfinite(r.thin) and (Etr.t < r.t - pd.Timedelta(hours=1)).sum() >= 100
                and r.thin <= Etr[Etr.t < r.t - pd.Timedelta(hours=1)].thin.quantile(1/3)]
        lab = f"[{hold_h*5//60}h] dump>={thr:.0%}"
        C.show(f"EXAM A {lab} (порог из обучающих монет)", Eh.loc[selA])
        # (B) own past
        C.coins = {k: v for k, v in hold.items() if k != "BTCUSDT"}
        _, SB = C.events(thr=thr, hold=hold_h)
        C.show(f"EXAM B {lab} (порог из своего прошлого)", SB)
        C.show(f"       все дампы {lab} без фильтра стакана", Eh[Eh.t >= pd.Timestamp('2023-06-01', tz='UTC')])
        if thr == 0.05 and hold_h == 48:
            S = Eh.loc[selA]
            print("   по монетам:", {k: (int(v['count']), round(v['mean']*100, 2)) for k, v in S.groupby('sym').net.agg(['count', 'mean']).iterrows()})
            for dl in [1, 3]:
                C.coins = {k: v for k, v in hold.items() if k != "BTCUSDT"}
                Ed = C.events(thr=thr, delay=dl)[0]
                selD = [j for j, r in Ed.iterrows() if np.isfinite(r.thin) and (Etr.t < r.t - pd.Timedelta(hours=1)).sum() >= 100
                        and r.thin <= Etr[Etr.t < r.t - pd.Timedelta(hours=1)].thin.quantile(1/3)]
                C.show(f"   EXAM A вход с задержкой {5*dl} мин", Ed.loc[selD])
