import pandas as pd, numpy as np
r = pd.read_csv('trail_entry_trades.csv.gz')
def t_day(v, t):
    d = v.groupby(t // 86400).sum(); return d.mean() / d.std() * np.sqrt(len(d))
rows = []
for sel, g in r.groupby('sel'):
    base = g['base|ex_base']
    mid = g.t.median()
    for c in [c for c in g.columns if '|ex_' in c]:
        v = g[c]; ok = v.notna(); dl = (v - base)[ok]
        mon = v.groupby(g.month).mean()
        rows.append(dict(sel=sel, var=c, n=int(ok.sum()), taken=round(ok.mean(), 3), mean_r=round(v.mean(), 4),
                         pct=round((v * g.risk_frac * 100).mean(), 3), sum_r=round(v.sum(), 0), base_same=round(base[ok].mean(), 4),
                         d_vs_base=round(dl.mean(), 4), t_d=round(dl.mean() / dl.std() * np.sqrt(len(dl)), 1) if dl.std() > 0 else 0,
                         h1=round(v[g.t < mid].mean(), 3), h2=round(v[g.t >= mid].mean(), 3), t_day=round(t_day(v[ok], g.t[ok]), 1),
                         mon_pos=f"{(mon > 0).sum()}/{len(mon)}"))
R = pd.DataFrame(rows); R.to_csv('trail_entry_results.csv', index=False)
pd.set_option('display.width', 250); print(R.to_string())
