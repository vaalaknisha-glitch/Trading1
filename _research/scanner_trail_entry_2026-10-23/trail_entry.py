"""Трейлинг-вход и варианты трейлинг-выхода поверх входов модели сканера (walk-forward, 23.10.2026).

Входы: сделки G0 (стоп 2 ATR 5m, цель 2R, 6 ч) из wf_jobs (build_entries.py) —
прогноз > 0 (как сканер) и верхние 10 % прогнозов месяца. Прогнозы вне выборки (помесячный walk-forward).
Трейлинг-вход: после сигнала ждём до W минут; лонг — вход стоп-ордером, когда цена поднимется на X от минимума
после сигнала (шорт зеркально). Не сработал за W — сделки нет. Стоп 2 ATR от фактического входа, цель 2R,
трейлинг 2 ATR после +1R по закрытию минуты, 6 ч от входа. Минута входа — пессимистично: если её
экстремум задел новый стоп, это стоп. Издержки проекта 0.07 % (крупные) / 0.12 % за сторону, funding не учтён
(в базе тоже пересчитано без него, сравнение честное). ATR постоянный от сигнала.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/claude/scanner_hist')
HERE = Path(__file__).resolve().parent
MAJORS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"}
H = 360
# вход: (имя, тип, X, окно мин)
ENTRY = [('base', None, 0, 0)] + [(f'pct{x}_w{w}', 'pct', x / 100, w) for x in (0.2, 0.3, 0.5, 1.0) for w in (30, 60)] + \
        [(f'atr{x}_w60', 'atr', x, 60) for x in (0.5, 1.0)]
# выход: (имя, включение трейлинга в R, трейлинг в ATR, цель R)
EXIT = [('ex_base', 1.0, 2.0, 2.0), ('ex_on1_k1', 1.0, 1.0, 2.0), ('ex_on0.5_k1.5', 0.5, 1.5, 2.0),
        ('ex_on1.5_k1', 1.5, 1.0, 2.0), ('ex_on1_k1.5_notarget', 1.0, 1.5, np.inf), ('ex_fixed', np.inf, 0, 2.0)]


def exit_r(seg, j0, entry, d, atr, c, on_r=1.0, tk=2.0, rew=2.0, entry_bar=None):
    """seg — минуты после входа (вход до seg[0]). Возвращает чистый R."""
    risk = 2 * atr
    stop0 = entry - d * risk
    tg = entry + d * rew * risk
    if entry_bar is not None:  # минута входа: пессимистично стоп, если экстремум минуты за стопом
        lo_e = entry_bar[3] if d == 1 else entry_bar[2]
        if d * (lo_e - stop0) <= 0:
            return (-risk - c * (entry + stop0)) / risk
    s = seg[:H]
    op, hi, lo, cl = s[:, 1], s[:, 2], s[:, 3], s[:, 4]
    best = np.maximum.accumulate(cl) if d == 1 else np.minimum.accumulate(cl)
    on = d * (cl - entry) >= on_r * risk
    cand = np.where(on, best - d * tk * atr, -np.inf * d)
    st_after = np.maximum(stop0, np.maximum.accumulate(cand)) if d == 1 else np.minimum(stop0, np.minimum.accumulate(cand))
    st = np.r_[stop0, st_after[:-1]]
    if d == 1:
        hs, ht, rs, rt = lo <= st, hi >= tg, cl <= st, cl >= tg
    else:
        hs, ht, rs, rt = hi >= st, lo <= tg, cl >= st, cl <= tg
    ev = hs | ht | rs | rt
    ev[-1] = True
    j = int(np.argmax(ev))
    if hs[j]:
        fill = min(op[j], st[j]) if d == 1 else max(op[j], st[j])
    elif ht[j]:
        fill = tg
    else:
        fill = cl[j]
    return (d * (fill - entry) - c * (entry + fill)) / risk


def load_m(sym, t0, t1):
    mos = pd.period_range(pd.Timestamp(t0, unit='s'), pd.Timestamp(t1, unit='s'), freq='M').strftime('%Y-%m')
    parts = [np.load(p) for mo in mos if (p := ROOT / 'm1' / sym / f'{sym}-{mo}.npy').exists()]
    a = np.concatenate(parts)
    return a[np.unique(a[:, 0], return_index=True)[1]]


def job(args):
    sym, tr = args
    m = load_m(sym, tr.t.min(), tr.t.max() + 86400)
    tt = m[:, 0]
    c = 0.0007 if sym in MAJORS else 0.0012
    out = []
    for r in tr.itertuples():
        i0 = np.searchsorted(tt, r.t)
        if i0 >= len(m) or tt[i0] != r.t or i0 + 60 + H + 1 > len(m) or tt[i0 + 60 + H] != r.t + (60 + H) * 60:
            continue  # нужен непрерывный кусок
        d = 1 if r.side == 0 else -1
        op0 = m[i0, 1]
        atr = r.risk_frac * op0 / 2
        o = dict(t=r.t, sym=sym, side=r.side, month=r.month, sel=r.method, r_proj_hist=r.r_proj, risk_frac=r.risk_frac)
        for en, kind, x, w in ENTRY:
            if kind is None:
                rr = {ex: exit_r(m[i0:], 0, op0, d, atr, c, *p) for ex, *p in EXIT}
                o.update({f'{en}|{k}': v for k, v in rr.items()})
                o[f'{en}|wait'] = 0
                continue
            win = m[i0:i0 + w]
            lo = win[:, 3] if d == 1 else win[:, 2]
            hi = win[:, 2] if d == 1 else win[:, 3]
            ext = np.minimum.accumulate(lo) if d == 1 else np.maximum.accumulate(lo)
            off = x * op0 if kind == 'pct' else x * atr
            trig = ext + d * off  # от экстремума по предыдущую минуту включительно
            hit = d * (hi[1:] - trig[:-1]) >= 0
            if not hit.any():
                o[f'{en}|wait'] = -1
                continue
            j = int(np.argmax(hit)) + 1
            e = max(win[j, 1], trig[j - 1]) if d == 1 else min(win[j, 1], trig[j - 1])
            ex_all = {}
            for ex, *p in EXIT if en in ('pct0.3_w60', 'pct0.5_w60') else EXIT[:1]:
                ex_all[ex] = exit_r(m[i0 + j + 1:], 0, e, d, atr, c, *p, entry_bar=win[j])
            o.update({f'{en}|{k}': v for k, v in ex_all.items()})
            o[f'{en}|wait'] = j
        out.append(o)
    return pd.DataFrame(out)


if __name__ == '__main__':
    t = pd.read_csv(HERE / 'entries.csv.gz')  # build_entries.py: точные времена из wf_jobs
    if len(sys.argv) > 1:
        t = t[t.sym.isin(t.sym.unique()[:int(sys.argv[1])])]
    jobs = [(s, g) for s, g in t.groupby('sym')]
    with Pool(4) as pool:
        res = pd.concat(pool.map(job, jobs, chunksize=1))
    res.to_csv(HERE / 'trail_entry_trades.csv.gz', index=False, float_format='%.5g')
    print(len(res))
