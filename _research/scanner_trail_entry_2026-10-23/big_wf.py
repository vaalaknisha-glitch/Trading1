"""Walk-forward: модель входа, обученная на «большую цель» (5R/24 ч, 10R/48 ч, стоп 2 ATR, без трейлинга).
Как scanner_ai_wf: те же 243 признака, тот же HGB, переобучение каждый месяц на прошлом, тест — следующий месяц.
Варианты: reg5 / reg10 — регрессия чистого R такой сделки; clf5 — классификатор «дойдёт до +5R раньше стопа»,
прогноз денег = p·(средний R попаданий) + (1−p)·(средний R промахов) по обучению. Отбор: прогноз > 0 и верхние 10 %."""
import sys, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scanner_ai_wf as W
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path('/home/claude/scanner_hist')
JOBS = ROOT / 'big_jobs'
VAR = {'reg5': (0, 'reg'), 'reg10': (1, 'reg'), 'clf5': (0, 'clf')}


def prep():
    D = W.load(ROOT)
    T, R, HIT, RF, HO = [], [], [], [], []
    for p in sorted((ROOT / 'feat').glob('*.npz')):
        f = ROOT / 'big_labels' / f'{p.stem}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        T.append(z['t']); R.append(z['r']); HIT.append(z['hit']); RF.append(z['rf']); HO.append(z['hold'])
    t = np.concatenate(T); o = np.argsort(t, kind='stable')
    assert np.array_equal(t[o], D['t'])
    D['r_scan'] = np.concatenate(R)[o]; D['hit'] = np.concatenate(HIT)[o]
    D['risk_frac'] = np.concatenate(RF)[o]; D['hold_min'] = np.concatenate(HO)[o]
    return D


def fit_clf(rows, g, test_idx):
    D = W.D
    rng = np.random.default_rng(7)
    n_all = len(rows[0]) + len(rows[1])
    if n_all > W.MAX_TRAIN:
        rows = [np.sort(rng.choice(r, int(len(r) * W.MAX_TRAIN / n_all), replace=False)) for r in rows]
    base = list(range(D['x'].shape[1]))
    smp = D['x'][np.sort(rng.choice(rows[0], min(len(rows[0]), 200_000), replace=False))]
    use = [c for c in base if np.isfinite(smp[:, c]).sum() > 1 and np.nanmin(smp[:, c]) != np.nanmax(smp[:, c])]
    X = np.empty((n_all if n_all <= W.MAX_TRAIN else len(rows[0]) + len(rows[1]), len(use) + 2))
    W.design(rows[0], g, 0, use, X[:len(rows[0])]); W.design(rows[1], g, 1, use, X[len(rows[0]):])
    y = np.concatenate([D['hit'][rows[s], g, s] for s in (0, 1)])
    r = np.concatenate([D['r_scan'][rows[s], g, s] for s in (0, 1)])
    opened = np.concatenate([D['t'][rows[s]] for s in (0, 1)])
    _, inv, cnt = np.unique(opened, return_inverse=True, return_counts=True)
    w = 1 / cnt[inv]; w *= len(w) / w.sum()
    m_hit, m_miss = np.average(r[y == 1], weights=w[y == 1]), np.average(r[y == 0], weights=w[y == 0])
    clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=10,
                                         learning_rate=.06, early_stopping=False, random_state=42018).fit(X, y, sample_weight=w)
    del X
    preds = []
    for s in (0, 1):
        p = clf.predict_proba(W.design(test_idx, g, s, use))[:, 1]
        ev = p * m_hit + (1 - p) * m_miss
        ev[~np.isfinite(D['r_scan'][test_idx, g, s])] = -np.inf
        preds.append(ev)
    return preds


def run(job):
    v, mo = job
    ck = JOBS / f'{v}_{mo}.npz'
    if ck.exists():
        return job, 0
    g, kind = VAR[v]
    t0 = time.time()
    ms = pd.Timestamp(mo + '-01', tz='UTC').timestamp()
    test_idx = np.flatnonzero(W.D['month'] == mo)
    rows = W.train_rows(g, ms)
    pl, ps = (W.fit_predict(rows, g, test_idx, None) if kind == 'reg' else fit_clf(rows, g, test_idx))
    np.savez(ck, idx=test_idx, side=np.where(pl >= ps, 0, 1), pred=np.maximum(pl, ps))
    return job, time.time() - t0


if __name__ == '__main__':
    JOBS.mkdir(exist_ok=True)
    W.D = prep()
    months = sorted(set(W.D['month']))[3:]
    jobs = [(v, mo) for mo in months for v in VAR if not (JOBS / f'{v}_{mo}.npz').exists()]
    print('строк', len(W.D['t']), 'задач', len(jobs), flush=True)
    with Pool(3, maxtasksperchild=1) as pool:
        for job, sec in pool.imap_unordered(W.run_month if False else run, jobs):
            print(job, f'{sec:.0f} с', flush=True)
    print('готово', flush=True)
