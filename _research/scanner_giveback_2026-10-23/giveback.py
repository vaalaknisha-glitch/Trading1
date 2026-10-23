"""Правило «отдала часть прибыли» поверх выхода сканера на истории (23.10.2026, вопрос Ивана).

Входы — те же сделки модели G0 вне выборки, что в ../scanner_trail_entry_2026-10-23 (entries.csv.gz).
База: стоп 2 ATR, цель 2R, трейлинг 2 ATR после +1R, 6 ч. Правило: когда лучшее закрытие дошло до +A R,
выйти по закрытию свечи, если цена отдала долю G от лучшего хода (закрытие ≤ вход + (1−G)·(лучшее − вход)).
Проверка по закрытию каждой 1m свечи или только 5m (как решает ИИ выхода). Издержки проекта, funding не учтён.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scanner_trail_entry_2026-10-23'))
from trail_entry import load_m, MAJORS, H

HERE = Path(__file__).resolve().parent
V = [('base', None, None, 1)] + [(f'a{a}_g{g}_{s}m', a, g, s) for a in (0.5, 0.7, 1.0) for g in (0.3, 0.5, 0.7) for s in (1, 5)]


def sim(s, entry, d, atr, c, act, give, step, t0):
    risk = 2 * atr
    stop0 = entry - d * risk
    tg = entry + 2 * d * risk
    s = s[:H]
    op, hi, lo, cl = s[:, 1], s[:, 2], s[:, 3], s[:, 4]
    best = np.maximum.accumulate(cl) if d == 1 else np.minimum.accumulate(cl)
    on = d * (cl - entry) >= risk
    cand = np.where(on, best - d * 2 * atr, -np.inf * d)
    st_after = np.maximum(stop0, np.maximum.accumulate(cand)) if d == 1 else np.minimum(stop0, np.minimum.accumulate(cand))
    st = np.r_[stop0, st_after[:-1]]
    if d == 1:
        hs, ht, rs, rt = lo <= st, hi >= tg, cl <= st, cl >= tg
    else:
        hs, ht, rs, rt = hi >= st, lo <= tg, cl >= st, cl <= tg
    gb = np.zeros(len(s), bool)
    if act is not None:
        fav = d * (best - entry)
        armed = fav >= act * risk
        check = ((s[:, 0] + 60) % (step * 60) == 0)
        gb = armed & check & (d * (cl - entry) <= (1 - give) * fav)
    ev = hs | ht | rs | rt | gb
    ev[-1] = True
    j = int(np.argmax(ev))
    if hs[j]:
        fill = min(op[j], st[j]) if d == 1 else max(op[j], st[j])
    elif ht[j]:
        fill = tg
    else:
        fill = cl[j]
    return (d * (fill - entry) - c * (entry + fill)) / risk, bool(gb[j] and not (hs[j] or ht[j] or rs[j] or rt[j]))


def job(args):
    sym, tr = args
    m = load_m(sym, tr.t.min(), tr.t.max() + 86400)
    tt = m[:, 0]
    c = 0.0007 if sym in MAJORS else 0.0012
    out = []
    for r in tr.itertuples():
        i0 = np.searchsorted(tt, r.t)
        if i0 >= len(m) or tt[i0] != r.t or i0 + H + 1 > len(m) or tt[i0 + H] != r.t + H * 60:
            continue
        d = 1 if r.side == 0 else -1
        op0 = m[i0, 1]
        atr = r.risk_frac * op0 / 2
        o = dict(t=r.t, sym=sym, month=r.month, sel=r.method, risk_frac=r.risk_frac)
        for name, a, g, st in V:
            o[name], o[name + '_hit'] = sim(m[i0:], op0, d, atr, c, a, g, st, r.t)
        out.append(o)
    return pd.DataFrame(out)


if __name__ == '__main__':
    t = pd.read_csv(HERE.parent / 'scanner_trail_entry_2026-10-23' / 'entries.csv.gz')
    if len(sys.argv) > 1:
        t = t[t.sym.isin(t.sym.unique()[:int(sys.argv[1])])]
    with Pool(4) as pool:
        res = pd.concat(pool.map(job, [(s, g) for s, g in t.groupby('sym')], chunksize=1))
    res.to_csv(HERE / 'giveback_trades.csv.gz', index=False, float_format='%.5g')
    rows = []
    for sel, g in res.groupby('sel'):
        b = g.base; mid = g.t.median()
        for name, *_ in V:
            v = g[name]; dl = v - b; mon = v.groupby(g.month).mean(); dm = dl.groupby(g.month).sum()
            top3 = dl.groupby(g.sym).sum().nlargest(3).index
            rows.append(dict(sel=sel, var=name, n=len(v), mean_r=round(v.mean(), 4), pct=round((v * g.risk_frac * 100).mean(), 3),
                             d=round(dl.mean(), 4), t_d=round(dl.mean() / dl.std() * np.sqrt(len(dl)), 1) if dl.std() > 0 else 0,
                             d_h1=round(dl[g.t < mid].mean(), 4), d_h2=round(dl[g.t >= mid].mean(), 4),
                             d_months_pos=f'{(dm > 0).sum()}/{len(dm)}', d_no_top3=round(dl[~g.sym.isin(top3)].mean(), 4),
                             fired=round(g[name + '_hit'].mean(), 3) if name != 'base' else 0, months_pos=f'{(mon > 0).sum()}/{len(mon)}'))
    R = pd.DataFrame(rows); R.to_csv(HERE / 'giveback_results.csv', index=False)
    pd.set_option('display.width', 250); print(R.to_string())
