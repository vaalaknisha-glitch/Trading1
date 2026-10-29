import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard'); sys.path.insert(0, '/home/user/research')
from backend.vivaly import scalp, universe as U
from backend.vivaly.config import Settings
from shiftstore import ShiftStore
ROOT = Path('/home/user/ydata')
s = Settings()
hist = {int(k): v for k, v in json.loads((ROOT / 'universe_history.json').read_text())['days'].items()}
members = U.members(hist, min(hist), max(hist))
meta = json.loads(Path('out/meta.json').read_text())
symbols = meta['symbols']
out = {}
for R in (meta['exam'][0] + 8 * 86400, meta['exam'][0] + 20 * 86400):
    for lag in (-4, 5):
        store = ShiftStore(ROOT / 'bars'); store.lag = lag
        d = scalp.Data(store, symbols, members, R - 14 * 86400 - 960, R + 2 * 86400, s)
        X, y, names = d.training(d.time < R - 960, np.random.default_rng(1))
        b = scalp.fit(X, y, names)
        te = np.flatnonzero((d.time >= R) & np.isfinite(d.stop))
        p = scalp.predict(b, names, d.names, d.matrix[te], d.stop[te])
        best, sl = p.max(1), p[:, 0] >= p[:, 1]
        net = np.where(sl, d.net['LONG'][te], d.net['SHORT'][te]); held = np.where(sl, d.held['LONG'][te], d.held['SHORT'][te])
        ok = np.isfinite(net)
        g = b.feature_importance('gain'); g = g / g.sum()
        r = dict(oi_gain=round(float(g[names.index('oi_chg_5')]), 3) if 'oi_chg_5' in names else None)
        for thr in (0.0, -0.2):
            tk = scalp.portfolio(d.time[te][ok], d.symbol[te][ok], best[ok], held[ok], s, thr)
            r[thr] = (len(tk), round(float(net[ok][tk].mean()), 3) if len(tk) else None)
        out[f'{R}_{lag}'] = r
        print(R, 'lag', lag, r, flush=True)
        del d, X, y
Path('out/oi_shift.json').write_text(json.dumps(out, indent=1))
