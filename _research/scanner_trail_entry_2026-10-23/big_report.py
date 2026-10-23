import json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/claude/scanner_hist')
T, S, R, RF, HIT = [], [], [], [], []
for p in sorted((ROOT / 'feat').glob('*.npz')):
    f = ROOT / 'big_labels' / f'{p.stem}.npz'
    if not f.exists():
        continue
    z = np.load(f); T.append(z['t']); S.append(np.full(len(z['t']), p.stem)); R.append(z['r']); RF.append(z['rf']); HIT.append(z['hit'])
t = np.concatenate(T); o = np.argsort(t, kind='stable')
t, s, r, rf, hit = t[o], np.concatenate(S)[o], np.concatenate(R)[o], np.concatenate(RF)[o], np.concatenate(HIT)[o]
G = {'reg5': 0, 'reg10': 1, 'clf5': 0}
def st(tr):
    v = tr.r; day = v.groupby(tr.t // 86400).sum(); mon = v.groupby(tr.month).mean()
    bs = v.groupby(tr.sym).sum().nlargest(3).index; srt = v.sort_values(ascending=False); k = max(1, len(v) // 100)
    return dict(n=len(v), mean_r=round(v.mean(), 4), pct=round((v * tr.rf * 100).mean(), 3), win=round((v > 0).mean(), 3),
                hit=round(tr.hit.mean(), 3), t_day=round(day.mean() / day.std() * np.sqrt(len(day)), 2),
                months_pos=f'{(mon > 0).sum()}/{len(mon)}', no_top3=round(v[~tr.sym.isin(bs)].mean(), 4),
                no_top1pct=round(srt.iloc[k:].mean(), 4),
                by_year={y: round(x, 4) for y, x in v.groupby(tr.month.str[:4]).mean().items()})
res = {}
for v, g in G.items():
    fs = sorted((ROOT / 'big_jobs').glob(f'{v}_*.npz'))
    for rule in ('pred_gt_0', 'top10pct', 'top1pct'):
        parts = []; qs = []
        for f in fs:
            z = np.load(f); idx, side, pred = z['idx'], z['side'], z['pred']; fin = np.isfinite(pred)
            k = fin & (pred > 0) if rule == 'pred_gt_0' else fin & (pred >= np.quantile(pred[fin], .9 if rule == 'top10pct' else .99))
            i, sd = idx[k], side[k]
            parts.append(pd.DataFrame(dict(t=t[i], sym=s[i], month=f.stem.split('_')[-1], r=r[i, g, sd], rf=rf[i, g, sd], hit=hit[i, g, sd], pred=pred[k])))
        tr = pd.concat(parts).dropna(subset=['r'])
        out = st(tr) if len(tr) > 5 else dict(n=len(tr))
        if len(tr) > 50:
            out['by_pred_quintile'] = {int(a): round(b, 4) for a, b in tr.r.groupby(pd.qcut(tr.pred, 5, labels=False, duplicates='drop')).mean().items()}
        res[f'{v}_{rule}'] = out
# безусловно (все точки, обе стороны) в тестовые месяцы
months = pd.to_datetime(t, unit='s').strftime('%Y-%m'); test = months >= sorted(set(months))[3]
for name, g in (('all_5R', 0), ('all_10R', 1)):
    v = r[test, g, :].ravel(); res[name] = dict(mean_r=round(float(np.nanmean(v)), 4), hit=round(float(hit[test, g, :].mean()), 3))
json.dump(res, open('big_results.json', 'w'), ensure_ascii=False, indent=1, default=float)
for k, v in res.items():
    print(k, {a: b for a, b in v.items() if a not in ('by_year',)}, v.get('by_year'))
