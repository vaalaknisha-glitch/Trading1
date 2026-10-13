"""Freeze the rule threshold and train the final AI model on ALL 31 coins (all history)."""
import sys, json, numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x"]
src = open("/home/claude/fl/hybrid.py").read().split("# ---------- capitulation RULE")[0]
exec(src)
from sklearn.ensemble import HistGradientBoostingRegressor
# rule threshold: lowest third of book_thin_1 among all 5% dumps (candidates set already has 1h cooldown)
d = E[(E.r1h <= -0.05)].book_thin_1.dropna()
thr = float(d.quantile(1 / 3))
print("dumps used:", len(d), "thin threshold (1/3 quantile):", thr)
y = E.fwd.clip(-0.2, 0.2)
ok = y.notna()
mdl = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.03, max_depth=4, min_samples_leaf=150,
                                    l2_regularization=5, random_state=0).fit(E.loc[ok, FEATS].to_numpy(dtype=float), y[ok].to_numpy())
import sklearn
joblib.dump(dict(model=mdl, features=FEATS, trained_rows=int(ok.sum()), trained_until=str(E.t.max()),
                 sklearn=sklearn.__version__, target="4h forward return, 5m bar close, Binance USD-M"),
            "/home/claude/cap/ai_model.joblib")
json.dump(dict(book_thin_1_threshold=thr, dump_threshold=-0.05, dumps_used=int(len(d)),
               computed_from="31 coins Binance archive 2023-01..2026-10, 1h-cooldown candidates"),
          open("/home/claude/cap/rule_frozen.json", "w"), indent=1)
print("features:", FEATS)
# save a small parity sample: raw arrays for 2 coins + reference features at some indices
E[["sym", "t"] + FEATS].sample(400, random_state=1).to_pickle("/home/claude/cap/parity_ref.pkl")
