"""Разложение корреляции прогноза: с результатом до издержек (gross R) и с минус издержками в R. 24.10.2026."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '/home/claude/trading/_research')
import scanner_ai_wf as wf
D = wf.load(Path('/home/claude/scanner_hist')); gi = wf.GN.index('G0_2atr5m_2R_6h')
J = Path('/home/claude/trading/_research/entry_models_2026-10-24/jobs')
out = {}
for name in ('hgb', 'lgbm', 'ridge'):
    I, S, P = [], [], []
    for mo in sorted(set(D['month']))[3:]:
        if name == 'hgb':
            z = np.load(f'/home/claude/scanner_hist/wf_jobs/G0_2atr5m_2R_6h_{mo}.npz'); i, s, p = z['full_idx'], z['full_side'], z['full_pred']
        else:
            z = np.load(J / f'{name}_{mo}.npz'); i, s, p = z['idx'], z['side'], z['pred']
        f = np.isfinite(p); I.append(i[f]); S.append(s[f]); P.append(p[f])
    i, s, p = map(np.concatenate, (I, S, P))
    g = D['gross_r'][i, gi, s]; c = D['cost_unit'][i, gi, s]
    ok = np.isfinite(g)
    sp = lambda a, b: round(float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method='spearman')), 4)
    out[name] = dict(corr_gross=sp(p, g), corr_minus_cost=sp(p, -c))
print(json.dumps(out))
