"""Другая модель входа на той же истории (24.10.2026, вопрос владельца: «может, взять модель сильнее и гибче?»).

Те же данные, признаки, цель (чистый R сделки G0: стоп 2 ATR, цель 2R, 6 ч), тот же помесячный walk-forward,
что в scanner_ai_wf.py (FINDINGS §19); меняется только модель:
  lgbm  — LightGBM: 600 деревьев по 63 листа, lr 0.03, подвыборка строк/признаков (в ~50 раз «сильнее» модели бота);
  ridge — линейная регрессия с регуляризацией на стандартизованных признаках (самая простая модель).
Модель бота (HGB) — уже посчитанные прогнозы из wf_jobs.
  python entry_models.py /home/claude/scanner_hist out.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scanner_ai_wf as wf  # noqa: E402

G = 'G0_2atr5m_2R_6h'
MODELS = ('lgbm', 'ridge')


def make(name):
    if name == 'lgbm':
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=600, num_leaves=63, learning_rate=0.03, min_child_samples=500,
                                 subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10,
                                 n_jobs=4, verbose=-1, random_state=1)
    from sklearn.linear_model import Ridge
    return Ridge(alpha=100.0)


class Scaled:
    """Ridge: пропуски → медиана обучения, обрезка 1/99 %, стандартизация."""
    def __init__(self, reg):
        self.reg = reg

    def fit(self, X, y, sample_weight=None):
        self.med = np.nanmedian(X, axis=0)
        self.lo, self.hi = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
        Z = self._z(X, fit=True)
        self.reg.fit(Z, y, sample_weight=sample_weight)
        return self

    def _z(self, X, fit=False):
        X = np.where(np.isfinite(X), X, self.med)
        X = np.clip(X, self.lo, self.hi)
        if fit:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        return (X - self.mu) / self.sd

    def predict(self, X):
        return self.reg.predict(self._z(X))


def fit_predict(rows, gi, test_idx, name):
    orig = wf.model
    wf.model = (lambda: make(name)) if name == 'lgbm' else (lambda: Scaled(make(name)))
    try:
        return wf.fit_predict(rows, gi, test_idx, None)
    finally:
        wf.model = orig


def main(root, out):
    root, out = Path(root), Path(out)
    jobs = out.parent / 'jobs'
    jobs.mkdir(exist_ok=True)
    wf.D = wf.load(root)
    D = wf.D
    gi = wf.GN.index(G)
    months = sorted(set(D['month']))
    test_months = months[3:]
    res = {}
    for name in MODELS:
        for mo in test_months:
            ck = jobs / f'{name}_{mo}.npz'
            if ck.exists():
                continue
            t0 = time.time()
            ms = pd.Timestamp(mo + '-01', tz='UTC').timestamp()
            idx = np.flatnonzero(D['month'] == mo)
            pl, ps = fit_predict(wf.train_rows(gi, ms), gi, idx, name)
            np.savez(ck, idx=idx, side=np.where(pl >= ps, 0, 1), pred=np.maximum(pl, ps))
            print(name, mo, f'{time.time() - t0:.0f} с', flush=True)
    for name in ('hgb',) + MODELS:
        sel = {'pred_gt_0': [], 'top10pct': []}
        allp = []
        for mo in test_months:
            if name == 'hgb':
                z = np.load(root / 'wf_jobs' / f'{G}_{mo}.npz')
                o = dict(idx=z['full_idx'], side=z['full_side'], pred=z['full_pred'])
            else:
                z = np.load(jobs / f'{name}_{mo}.npz')
                o = dict(idx=z['idx'], side=z['side'], pred=z['pred'])
            fin = np.isfinite(o['pred'])
            for rule, k in (('pred_gt_0', fin & (o['pred'] > 0)),
                            ('top10pct', fin & (o['pred'] >= (np.quantile(o['pred'][fin], .9) if fin.sum() > 10 else np.inf)))):
                sel[rule].append((o['idx'][k], o['side'][k], o['pred'][k]))
            allp.append((o['idx'][fin], o['side'][fin], o['pred'][fin]))
        res[name] = {}
        for rule, lst in sel.items():
            idx = np.concatenate([a for a, _, _ in lst]); side = np.concatenate([b for _, b, _ in lst])
            pred = np.concatenate([c for _, _, c in lst])
            tr = wf.trades_frame(idx, side, G)
            s = wf.summary(tr)
            s['by_pred_quintile_mean_r'] = {int(k): round(float(v), 4) for k, v in
                                            tr.r_proj.groupby(pd.qcut(pred, 5, labels=False, duplicates='drop')).mean().items()}
            res[name][rule] = {k: s[k] for k in ('n', 'mean_r', 'mean_pct', 't_daily', 'months_positive', 'by_year',
                                                 'mean_r_without_top3_coins', 'by_pred_quintile_mean_r') if k in s}
        idx = np.concatenate([a for a, _, _ in allp]); side = np.concatenate([b for _, b, _ in allp])
        pred = np.concatenate([c for _, _, c in allp])
        r = wf.trades_frame(idx, side, G).r_scan.to_numpy()
        ok = np.isfinite(r) & np.isfinite(pred)
        res[name]['corr_pred_vs_r_all_points'] = round(float(pd.Series(pred[ok]).corr(pd.Series(r[ok]), method='spearman')), 4)
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf8')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
