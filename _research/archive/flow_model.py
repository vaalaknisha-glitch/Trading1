"""Walk-forward test: can flow features pick profitable trades after 1h moves >= THR?
Trade: direction chosen by model (follow if predicted continuation > hurdle, fade if < -hurdle), time exit H.
Reported raw and BTC-hedged (position minus BTC move over the same window). Costs: 2*(fee+slip+0.05%)."""
import sys, numpy as np, pandas as pd, warnings, glob, os
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
THR = int(sys.argv[1]) if len(sys.argv) > 1 else 5
E = pd.read_pickle(f"/home/claude/fl/events_{THR}.pkl").sort_values("t").reset_index(drop=True)
LIQ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
E["cost"] = E.sym.map(lambda s: 2 * ((0.0007 if s in LIQ else 0.0012) + 0.0005))
# BTC move over the same forward window, in the move direction
btc = pd.read_csv("/home/claude/fl/data/BTCUSDT.csv.gz", index_col=0, usecols=["ts", "close"]).close
btc.index = pd.to_datetime(btc.index, unit="ms", utc=True)
btc = btc.asfreq("5min")
for hn, h in [("1h", 12), ("4h", 48), ("12h", 144)]:
    b = (btc.shift(-h) / btc - 1).reindex(E.t).values
    E[f"hcont_{hn}"] = E[f"cont_{hn}"] - E.dir * np.nan_to_num(b)
feats = ["prior24h", "dist_7d_high", "btc_1h", "vol_ratio", "taker_buy_share_1h", "taker_buy_share_last15m", "oi_chg_1h",
         "oi_chg_24h", "ls_acc", "ls_acc_chg_1h", "top_pos", "taker_ratio_1h", "funding", "book_imb_1pct", "book_thin_1pct", "move"]
E["absmove"] = E.move.abs(); feats.append("absmove")
X = E[feats].copy(); X["dir"] = E.dir
months = pd.date_range(pd.Timestamp("2024-01-01", tz="UTC"), E.t.max(), freq="MS")
pd.set_option("display.width", 200)
for H in ["4h", "12h"]:
    for target in [f"cont_{H}", f"hcont_{H}"]:
        pred = pd.Series(np.nan, index=E.index)
        for i, m in enumerate(months):
            nxt = months[i + 1] if i + 1 < len(months) else E.t.max() + pd.Timedelta(days=1)
            tr = E.t < m - pd.Timedelta(hours=12)
            te = (E.t >= m) & (E.t < nxt)
            if tr.sum() < 300 or te.sum() == 0: continue
            y = E.loc[tr, target].clip(-0.15, 0.15)
            mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=60,
                                                l2_regularization=5, random_state=0).fit(X[tr], y)
            pred[te] = mdl.predict(X[te])
        T = E[pred.notna()].copy(); T["pred"] = pred[pred.notna()]
        base_res = []
        for hurdle_mult in [1.0, 1.5, 2.0]:
            hurdle = T.cost * hurdle_mult
            side = np.where(T.pred > hurdle, 1, np.where(T.pred < -hurdle, -1, 0))
            net = side * T[target] - (side != 0) * T.cost
            tr_ = T[side != 0]; nn = net[side != 0]
            per = tr_.t.dt.year
            yrs = " ".join(f"{y}:{nn[per == y].mean()*100:+.2f}%({(per == y).sum()})" for y in sorted(per.unique()))
            print(f"{target:9s} hurdle {hurdle_mult}x cost | trades {len(nn):4d} of {len(T)} | net/trade {nn.mean()*100:+.2f}% | win {(nn>0).mean():.0%} "
                  f"| follow {int((side>0).sum())} fade {int((side<0).sum())} | {yrs} | coins+ {(tr_.assign(n=nn).groupby('sym').n.sum()>0).sum()}/{tr_.sym.nunique()}")
        print(f"   rank corr(pred, outcome) = {T.pred.corr(T[target], method='spearman'):+.3f}   (all {len(T)} test events)")
# simple rule from the univariate scan: dumps with thin book (lowest third of book_thin computed on TRAIN period) -> long
print("\nПростое правило: после дампа при тонком стакане — лонг (порог стакана считается только по прошлым данным)")
for H in ["4h", "12h"]:
    res = []
    for i, m in enumerate(months):
        nxt = months[i + 1] if i + 1 < len(months) else E.t.max() + pd.Timedelta(days=1)
        past = E[(E.t < m) & (E.dir < 0)]
        if len(past) < 150: continue
        thr = past.book_thin_1pct.quantile(1 / 3)
        cur = E[(E.t >= m) & (E.t < nxt) & (E.dir < 0) & (E.book_thin_1pct <= thr)]
        for _, r in cur.iterrows():
            res.append((r.t, r.sym, -r[f"cont_{H}"] - r.cost, -r[f"hcont_{H}"] - r.cost))
    R = pd.DataFrame(res, columns=["t", "sym", "net", "hnet"])
    yrs = " ".join(f"{y}:{R.net[R.t.dt.year == y].mean()*100:+.2f}%/{R.hnet[R.t.dt.year == y].mean()*100:+.2f}%" for y in sorted(R.t.dt.year.unique()))
    print(f"  выход через {H}: сделок {len(R)}, net {R.net.mean()*100:+.2f}%, с хеджем BTC {R.hnet.mean()*100:+.2f}%, win {(R.net>0).mean():.0%} | по годам (сырой/хедж) {yrs}")
