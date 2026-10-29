"""Research (owner 28.10, read-only): «Скальп 15» entry AI trained on 7/14/30 days (dense rows every 4 min, like live)
vs 90/180/330 days (rows every 32 min to fit memory; d30 also at 32 min as control) — walk-forward, retrain every
RETRAIN_D days, exam on the last 4 weeks (rows every 4 min). Live code: backend.vivaly.scalp (labels, features, fit).
Writes preds.npz + meta.json; metrics in report.py."""
import json, sys, time, gc
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import scalp, universe as U
from backend.vivaly.bars import BarStore
from backend.vivaly.config import Settings

ROOT, OUT = Path('/home/user/ydata'), Path('/home/user/research/out')
OUT.mkdir(exist_ok=True)
DAY = 86400
EXAM_D, RETRAIN_D = 28, 2
CAP = 450_000
DENSE_V, SPARSE_V = (7, 14, 30), (30, 90, 180, 330)
T0 = time.time()
log = lambda *a: print(round(time.time() - T0), *a, flush=True)
s = Settings()
store = BarStore(ROOT / 'bars')
hist = {int(k): v for k, v in json.loads((ROOT / 'universe_history.json').read_text())['days'].items()}
members = U.members(hist, min(hist), max(hist))
symbols = sorted(x for x in store.symbols() if len(list((ROOT / 'bars' / x).glob('2026-05-*.npy'))) >= 25)
end = max(store.last_minute(x) or 0 for x in ('BTCUSDT', 'ETHUSDT')) + 60
exam_end = (end - 3600) // 3600 * 3600
exam_start = exam_end - EXAM_D * DAY
first = 1759276800 + 22 * DAY                 # 2025-10-01 + feature warm-up
log('coins', len(symbols), 'exam', time.strftime('%Y-%m-%d %H:%M', time.gmtime(exam_start)), '->',
    time.strftime('%Y-%m-%d %H:%M', time.gmtime(exam_end)))
KEYS = ('net', 'label', 'held', 'best', 'worst')


def build(start, stop, every, chunk_days, tag):
    """Data rows in chunks (cross-section is per decision time, so chunks by time are exact)."""
    st = s.model_copy(update=dict(scalp_every_min=every))
    parts = []
    a = start
    while a < stop:
        b = min(stop, a + chunk_days * DAY)
        d = scalp.Data(store, symbols, members, a, b, st)
        if len(d.time):
            p = dict(time=d.time, symbol=d.symbol, stop=d.stop, matrix=d.matrix, names=d.names)
            for k in KEYS:
                for sd in ('LONG', 'SHORT'):
                    p[f'{k}_{sd}'] = getattr(d, k)[sd]
            parts.append(p)
        log(tag, time.strftime('%Y-%m-%d', time.gmtime(a)), len(d.time))
        del d
        gc.collect()
        a = b
    names = parts[0]['names']
    assert all(p['names'] == names for p in parts)
    out = dict(names=names)
    n = sum(len(p['time']) for p in parts)
    out['matrix'] = np.empty((n, len(names)), np.float32)
    i = 0
    for p in parts:
        out['matrix'][i:i + len(p['time'])] = p['matrix']
        i += len(p['time'])
        p['matrix'] = None
    for k in parts[0]:
        if k not in ('names', 'matrix'):
            out[k] = np.concatenate([p[k] for p in parts])
    return out


class D:
    """Duck-typed scalp.Data for scalp.Data.training."""
    def __init__(self, o):
        self.names, self.matrix, self.stop, self.time, self.symbol = o['names'], o['matrix'], o['stop'], o['time'], o['symbol']
        self.label = {sd: o[f'label_{sd}'] for sd in ('LONG', 'SHORT')}


hold = s.scalp_hold_min * 60
dense = build(exam_start - 31 * DAY, exam_end, 4, 6, 'dense')
log('dense rows', len(dense['time']), dense['matrix'].nbytes / 1e9)
sparse = build(first, exam_end - hold, 32, 30, 'sparse')
log('sparse rows', len(sparse['time']), sparse['matrix'].nbytes / 1e9)
assert dense['names'] == sparse['names']
exam = np.flatnonzero((dense['time'] >= exam_start) & (dense['time'] < exam_end) & np.isfinite(dense['stop']))
np.savez(OUT / 'exam.npz', **{k: dense[k][exam] for k in dense if k not in ('names', 'matrix')})
versions = [f'd{d}' for d in DENSE_V] + [f's{d}' for d in SPARSE_V]
preds = {v: np.full((len(exam), 2), np.nan, np.float32) for v in versions}
fitinfo, resume = [], exam_start
if (OUT / 'meta.json').exists():                       # resume after a stop: keep the finished retrain points
    old = json.loads((OUT / 'meta.json').read_text())
    oldp = dict(np.load(OUT / 'preds.npz'))
    if all(len(oldp[v]) == len(exam) for v in versions):
        preds, fitinfo, resume = oldp, old['fits'], old['done_until']
        log('resume from', time.strftime('%m-%d', time.gmtime(resume)))
rng = np.random.default_rng(11)
Dd, Ds = D(dense), D(sparse)
for R in range(resume, exam_end, RETRAIN_D * DAY):
    rows = exam[(dense['time'][exam] >= R) & (dense['time'][exam] < R + RETRAIN_D * DAY)]
    pos = np.searchsorted(exam, rows)
    cut = R - hold - 60
    for v in versions:
        src = Dd if v[0] == 'd' else Ds
        days = int(v[1:])
        m = (src.time >= cut - days * DAY) & (src.time < cut)
        if m.sum() > CAP:                    # memory: at most CAP decisions (s330 ran the 15 GB cloud out of memory)
            keep = np.zeros(len(m), bool)
            keep[np.sort(rng.choice(np.flatnonzero(m), CAP, replace=False))] = True
            m = keep
        if m.sum() < 1000 or src.time[m].min() > cut - days * DAY + 3 * DAY and days > 30:
            have = (cut - src.time[m].min()) / DAY if m.any() else 0
        else:
            have = days
        t1 = time.time()
        X, y, names = scalp.Data.training(src, m, rng)
        booster = scalp.fit(X, y, names)
        n = len(y)
        del X, y
        p = scalp.predict(booster, names, dense['names'], dense['matrix'][rows], dense['stop'][rows])
        preds[v][pos] = p
        fitinfo.append(dict(R=R, v=v, rows=n, days_have=round(float(have), 1), sec=round(time.time() - t1),
                            n_feat=len(names)))
        log(time.strftime('%m-%d', time.gmtime(R)), v, 'train rows', n, 'days', round(float(have), 1),
            'sec', round(time.time() - t1), 'pred>0.5', int((p.max(1) >= 0.5).sum()), 'of', len(p))
        del booster
    np.savez(OUT / 'preds.npz', **preds)
    (OUT / 'meta.json').write_text(json.dumps(dict(exam=[exam_start, exam_end], done_until=R + RETRAIN_D * DAY,
                                                   fits=fitinfo, symbols=symbols), indent=1))
log('done')
