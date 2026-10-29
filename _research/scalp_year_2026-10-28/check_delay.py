"""Realism check: the same chosen trades entered 0/1/2/3 minutes later (the bot acts seconds after the minute closes;
a big candle's close can be a wick price). Also what came before the entry (last 1/5/15 minutes move)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import scalp
from backend.vivaly.bars import BarStore, fill, C
from backend.vivaly.config import Settings
OUT = Path('/home/user/research/out')
s = Settings()
store = BarStore(Path('/home/user/ydata/bars'))
E = dict(np.load(OUT / 'exam.npz'))
P = dict(np.load(OUT / 'preds.npz'))
done = json.loads((OUT / 'meta.json').read_text())['done_until']
res = {}
for v in sys.argv[1].split(','):
    p = P[v]
    for thr in (0.0, -0.2):
        rows = np.flatnonzero(np.isfinite(p[:, 0]) & (E['time'] < done))
        best, sl = p.max(1), p[:, 0] >= p[:, 1]
        held = np.where(sl, E['held_LONG'], E['held_SHORT'])
        net0 = np.where(sl, E['net_LONG'], E['net_SHORT'])
        ok = rows[np.isfinite(net0[rows])]
        tk = ok[scalp.portfolio(E['time'][ok], E['symbol'][ok], best[ok], held[ok], s, thr)]
        out = {k: [] for k in ('d0', 'd1', 'd2', 'd3', 'pre1', 'pre5', 'pre15', 'mine0')}
        for sym in np.unique(E['symbol'][tk]):
            r = tk[E['symbol'][tk] == sym]
            t, raw = store.load(sym, int(E['time'][r].min()) - 86400, int(E['time'][r].max()) + 7200)
            x = fill(raw)
            at = np.searchsorted(t, E['time'][r] - 60)
            assert (t[at] == E['time'][r] - 60).all()
            sign = np.where(sl[r], 1.0, -1.0)
            for k in range(4):
                lab = scalp.entry_labels(t, x, raw, at + k, E['stop'][r], s)
                out[f'd{k}'] += list(np.where(sign > 0, lab['LONG'][0], lab['SHORT'][0]))
            c = x[:, C['close']]
            for n in (1, 5, 15):
                out[f'pre{n}'] += list(sign * (c[at] / c[at - n] - 1) * 100)
            out['mine0'] += list(net0[r])
        o = {k: round(float(np.nanmean(v_)), 3) for k, v_ in out.items()}
        o['n'] = len(tk)
        o['check_same'] = round(float(np.nanmax(np.abs(np.array(out['d0']) - np.array(out['mine0'])))), 5)
        res[f'{v}_th{thr}'] = o
        print(v, thr, o, flush=True)
(OUT / f'delay_{sys.argv[1].replace(",", "_")}.json').write_text(json.dumps(res, indent=1))
