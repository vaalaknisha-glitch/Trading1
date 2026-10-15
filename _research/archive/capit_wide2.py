import glob, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, capit_wide as W
ev = [e for f in sorted(glob.glob(f"{W.OUT2}/*.csv.gz")) for e in W.events(os.path.basename(f)[:-7], W.load(f), 2*(0.0012+0.0005))]
E = pd.DataFrame(ev).sort_values("t").reset_index(drop=True); E = E[np.isfinite(E.thin)].reset_index(drop=True)
for q in (1/3, 1/10, 1/20):
    sel = []
    for j, r in E.iterrows():
        past = E.thin[(E.t < r.t - pd.Timedelta(hours=1))]
        if len(past) >= 200 and r.thin <= past.quantile(q): sel.append(j)
    W.show(f"own-past threshold q={q:.2f}", E.loc[sel])
for lo, hi in ((-1, -0.08), (-0.08, -0.05)):
    W.show(f"rule & move in [{lo},{hi})", E[(E.thin <= 0.0173) & (E.move >= lo) & (E.move < hi)])
