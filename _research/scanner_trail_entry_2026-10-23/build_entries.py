"""Точные времена входов G0 из wf_jobs (в trades.csv.gz время округлено до 6 знаков — непригодно)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/claude/scanner_hist')
MAJ = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"}
T, S, RF, RP = [], [], [], []
for p in sorted((ROOT / 'feat').glob('*.npz')):
    z = np.load(p)
    if 'empty' in z.files:
        continue
    tu = np.load(ROOT / 'feat_turn' / f'{p.stem}.npy')
    ok = (tu[:, 0] >= 1e7) & (tu[:, 1] >= 30)
    c = 0.0007 if p.stem in MAJ else 0.0012
    T.append(z['t'][ok]); S.append(np.full(ok.sum(), p.stem))
    RF.append(z['risk_frac'][ok][:, 0, :])
    RP.append((z['gross_r'][:, 0, :] - c * z['cost_unit'][:, 0, :] + z['fund_r'][:, 0, :])[ok])
t, s, rf, rp = map(np.concatenate, (T, S, RF, RP))
o = np.argsort(t, kind='stable'); t, s, rf, rp = t[o], s[o], rf[o], rp[o]
rows = []
for f in sorted((ROOT / 'wf_jobs').glob('G0_2atr5m_2R_6h_*.npz')):
    z = np.load(f); mo = f.stem.split('_')[-1]
    idx, side, pred = z['full_idx'], z['full_side'], z['full_pred']
    fin = np.isfinite(pred); q = np.quantile(pred[fin], 0.9)
    for name, k in (('full_pred_gt_0', fin & (pred > 0)), ('full_top10pct', fin & (pred >= q))):
        i, sd = idx[k], side[k]
        rows.append(pd.DataFrame(dict(t=t[i].astype(np.int64), sym=s[i], side=sd, month=mo, method=name,
                                      risk_frac=rf[i, sd], r_proj=rp[i, sd], pred=pred[k])))
e = pd.concat(rows); e.to_csv('entries.csv.gz', index=False)
print(e.groupby('method').r_proj.agg(['size', 'mean']))
