import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import scalp, universe as U
from backend.vivaly.bars import BarStore
from backend.vivaly.config import Settings
ROOT = Path('/home/user/ydata')
s = Settings()
store = BarStore(ROOT / 'bars')
hist = {int(k): v for k, v in json.loads((ROOT / 'universe_history.json').read_text())['days'].items()}
members = U.members(hist, min(hist), max(hist))
symbols = sorted(x for x in store.symbols() if len(list((ROOT / 'bars' / x).glob('2026-05-*.npy'))) >= 25)
meta = json.loads(Path('out/meta.json').read_text())
R = meta['exam'][0] + 8 * 86400
d = scalp.Data(store, symbols, members, R - 14 * 86400 - 960, R + 2 * 86400, s)
tr = (d.time < R - 960)
X, y, names = d.training(tr, np.random.default_rng(1))
b = scalp.fit(X, y, names)
g = b.feature_importance('gain'); g = g / g.sum()
o = np.argsort(-g)
print([(names[i], round(float(g[i]), 3)) for i in o[:40]])
json.dump(dict(names=names, gain=g.tolist()), open('out/imp.json', 'w'))
# exam: model with and without the archive "metrics" features
te = np.flatnonzero((d.time >= R) & np.isfinite(d.stop))
def run(bst, nm, tag):
    p = scalp.predict(bst, nm, d.names, d.matrix[te], d.stop[te])
    best, sl = p.max(1), p[:, 0] >= p[:, 1]
    net = np.where(sl, d.net['LONG'][te], d.net['SHORT'][te]); held = np.where(sl, d.held['LONG'][te], d.held['SHORT'][te])
    ok = np.isfinite(net)
    for thr in (0.0, -0.2):
        tk = scalp.portfolio(d.time[te][ok], d.symbol[te][ok], best[ok], held[ok], s, thr)
        print(tag, thr, len(tk), round(float(net[ok][tk].mean()), 3) if len(tk) else None, flush=True)
run(b, names, 'all')
bad = [n for n in names if any(k in n for k in ('oi_', 'top_pos', 'global_acc', 'funding', 'liq', 'premium', 'book', 'taker'))]
print('dropped', bad)
keep = [i for i, n in enumerate(names) if n not in bad]
nm2 = [names[i] for i in keep]
b2 = scalp.fit(X[:, keep], y, nm2)
run(b2, nm2, 'price_only')
