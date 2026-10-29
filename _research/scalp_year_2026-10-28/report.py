"""Metrics of scalp_year.py: per version and exam week."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import scalp
from backend.vivaly.config import Settings
OUT = Path('/home/user/research/out')
s = Settings()
E = dict(np.load(OUT / 'exam.npz'))
P = dict(np.load(OUT / 'preds.npz'))
meta = json.loads((OUT / 'meta.json').read_text())
x0, x1 = meta['exam']
done = meta['done_until']
DAY = 86400
share = s.scalp_leverage * s.scalp_deposit_share


def rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind='stable')] = np.arange(len(a)); return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return None
    return float(np.corrcoef(rank(a[ok]), rank(b[ok]))[0, 1])


def xs_ic(times, a, b):
    """Mean per decision time Spearman (ranking of coins at the same minute)."""
    ok = np.isfinite(a) & np.isfinite(b)
    times, a, b = times[ok], a[ok], b[ok]
    o = np.argsort(times, kind='stable')
    times, a, b = times[o], a[o], b[o]
    cuts = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(times)]
    out = []
    for i, j in zip(cuts[:-1], cuts[1:]):
        if j - i >= 10:
            c = np.corrcoef(rank(a[i:j]), rank(b[i:j]))[0, 1]
            if np.isfinite(c):
                out.append(c)
    return float(np.mean(out)) if out else None


def pick(side_long, key):
    return np.where(side_long, E[f'{key}_LONG'], E[f'{key}_SHORT'])


def trades(rows, value, side_long, thr):
    net, held = pick(side_long, 'net')[rows], pick(side_long, 'held')[rows]
    ok = np.isfinite(net) & np.isfinite(value[rows])
    r = rows[ok]
    tk = scalp.portfolio(E['time'][r], E['symbol'][r], value[r], pick(side_long, 'held')[r], s, thr)
    r = r[tk]
    n = pick(side_long, 'net')[r]
    if not len(r):
        return dict(trades=0)
    return dict(trades=len(r), mean=round(float(n.mean()), 3), total=round(float(n.sum()), 2),
                win=round(float((n > 0).mean()), 3), long=round(float(side_long[r].mean()), 3),
                mfe=round(float(np.nanmean(pick(side_long, 'best')[r])), 3),
                mae=round(float(np.nanmean(pick(side_long, 'worst')[r])), 3),
                stops=round(float((pick(side_long, 'held')[r] < s.scalp_hold_min).mean()), 3),
                dep=round(float(n.sum()) * share, 1))


weeks = [(x0 + i * 7 * DAY, x0 + (i + 1) * 7 * DAY) for i in range(4) if x0 + i * 7 * DAY < done]
res = dict(weeks=[], versions={}, regime=[])
rng = np.random.default_rng(3)
for a, b in weeks:
    rows = np.flatnonzero((E['time'] >= a) & (E['time'] < min(b, done)))
    nl, ns = E['net_LONG'][rows], E['net_SHORT'][rows]
    res['regime'].append(dict(week=f"{np.datetime64(a, 's')}"[:10], decisions=len(rows),
                              all_long=round(float(np.nanmean(nl)), 3), all_short=round(float(np.nanmean(ns)), 3),
                              short_better=round(float(np.nanmean(ns > nl)), 3)))
    rv = rng.random(len(E['time']))
    rs = rng.random(len(E['time'])) < 0.5
    res['regime'][-1]['random_full'] = trades(rows, rv, rs, -1.0)
for v, p in P.items():
    out = []
    for a, b in weeks:
        rows = np.flatnonzero((E['time'] >= a) & (E['time'] < min(b, done)) & np.isfinite(p[:, 0]))
        best = p.max(1)
        side_long = p[:, 0] >= p[:, 1]
        both_p = np.r_[p[rows, 0], p[rows, 1]]
        both_n = np.r_[E['net_LONG'][rows], E['net_SHORT'][rows]]
        both_l = np.r_[E['label_LONG'][rows], E['label_SHORT'][rows]]
        bn = pick(side_long, 'net')
        w = dict(week=f"{np.datetime64(a, 's')}"[:10], decisions=len(rows),
                 ic_net=spearman(both_p, both_n), ic_label=spearman(both_p, both_l),
                 ic_xs=xs_ic(E['time'][rows], best[rows], bn[rows]),
                 # side choice: when the model prefers a side, how often is that side really better
                 side_hit=round(float(np.nanmean((E['net_LONG'][rows] > E['net_SHORT'][rows]) == side_long[rows])), 3),
                 above05=int((best[rows] >= 0.5).sum()), above0=int((best[rows] >= 0).sum()),
                 p99=round(float(np.quantile(best[rows], 0.99)), 3), p50=round(float(np.median(best[rows])), 3),
                 th05=trades(rows, best, side_long, 0.5), th0=trades(rows, best, side_long, 0.0),
                 thm1=trades(rows, best, side_long, -0.1), thm2=trades(rows, best, side_long, -0.2),
                 thm3=trades(rows, best, side_long, -0.3), full=trades(rows, best, side_long, -1e9))
        # top 1 % / 0.1 % of predictions (all decisions, no portfolio)
        for q in (0.9, 0.99, 0.999):
            sel = rows[best[rows] >= np.quantile(best[rows], q)]
            w[f'top{round((1 - q) * 100, 1)}%'] = round(float(np.nanmean(bn[sel])), 3)
        out.append(w)
    # calibration over the whole exam
    rows = np.flatnonzero(np.isfinite(p[:, 0]) & (E['time'] < done))
    best, side_long = p.max(1), p[:, 0] >= p[:, 1]
    bn = pick(side_long, 'net')
    edges = [-99, -1, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.25, 0.5, 99]
    cal = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = rows[(best[rows] >= lo) & (best[rows] < hi)]
        if len(sel):
            cal.append(dict(pred=f'{lo}..{hi}', n=len(sel), real_net=round(float(np.nanmean(bn[sel])), 3),
                            real_label=round(float(np.nanmean(pick(side_long, 'label')[sel])), 3),
                            long=round(float(side_long[sel].mean()), 2)))
    res['versions'][v] = dict(weeks=out, calibration=cal,
                              total=dict(th05=trades(rows, best, side_long, 0.5), th0=trades(rows, best, side_long, 0.0),
                                         thm1=trades(rows, best, side_long, -0.1), thm2=trades(rows, best, side_long, -0.2),
                                         thm3=trades(rows, best, side_long, -0.3),
                                         full=trades(rows, best, side_long, -1e9),
                                         ic_net=spearman(np.r_[p[rows, 0], p[rows, 1]], np.r_[E['net_LONG'][rows], E['net_SHORT'][rows]]),
                                         ic_xs=xs_ic(E['time'][rows], best[rows], bn[rows])))
(OUT / 'report.json').write_text(json.dumps(res, indent=1, default=float))
for r in res['regime']:
    print('REGIME', r)
for v, d in res['versions'].items():
    t = d['total']
    print(f"\n== {v}  IC {t['ic_net']:.3f} xsIC {t['ic_xs']:.3f}")
    for k in ('th05', 'th0', 'thm1', 'thm2', 'thm3', 'full'):
        print('  ', k, t[k])
    for w in d['weeks']:
        print('  ', w['week'], 'ic', round(w['ic_net'] or 0, 3), 'xs', round(w['ic_xs'] or 0, 3), 'side', w['side_hit'],
              'th05', w['th05'].get('trades'), w['th05'].get('mean'), 'th0', w['th0'].get('trades'), w['th0'].get('mean'), 'th-0.2', w['thm2'].get('trades'), w['thm2'].get('mean'),
              w['th0'].get('long'), 'top1%', w['top1.0%'], 'top0.1%', w['top0.1%'])
    for c in d['calibration']:
        print('   cal', c)
