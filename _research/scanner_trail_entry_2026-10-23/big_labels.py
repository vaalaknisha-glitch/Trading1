"""Метки «большой цели» для всех точек решения (как в scanner_ai_history: каждые 30 мин, вход по открытию минуты t).
Стоп 2 ATR 5m, без трейлинга; цель 5R / 24 ч и 10R / 48 ч. Сохраняет R сделки (издержки проекта и funding) и
попадание в цель. Порядок строк = feat/<SYM>.npz после фильтра оборота (как scanner_ai_wf.load)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner_ai_history import (load_minutes, contiguous_chunks, simulate, load_funding, MAJORS, PROJ_MAJOR,
                                PROJ_OTHER, MAX_STOP)
ROOT = Path('/home/claude/scanner_hist')
OUT = ROOT / 'big_labels'
GEO = [(5.0, 24), (10.0, 48)]


def job(sym):
    out = OUT / f'{sym}.npz'
    if out.exists():
        return sym
    z = np.load(ROOT / 'feat' / f'{sym}.npz')
    tu = np.load(ROOT / 'feat_turn' / f'{sym}.npy')
    ok = (tu[:, 0] >= 1e7) & (tu[:, 1] >= 30)
    t = z['t'][ok]
    rf = z['risk_frac'][ok][:, 0, :]  # G0: 2 ATR / open
    n = len(t)
    R = np.full((n, len(GEO), 2), np.nan, np.float32)
    HIT = np.zeros((n, len(GEO), 2), np.int8)
    RF = np.full((n, len(GEO), 2), np.nan, np.float32)
    HOLD = np.full((n, len(GEO), 2), np.nan, np.float32)
    if n:
        import pandas as pd
        mos = pd.period_range(pd.Timestamp(t.min(), unit='s') - pd.Timedelta(days=1), pd.Timestamp(t.max(), unit='s') + pd.Timedelta(days=3), freq='M').strftime('%Y-%m')
        a = load_minutes(ROOT, sym, list(mos))
        ft, fcum = load_funding(ROOT, sym)
        c = PROJ_MAJOR if sym in MAJORS else PROJ_OTHER
        for m in contiguous_chunks(a) if a is not None else []:
            inside = (t >= m[0, 0]) & (t <= m[-1, 0])
            pi = np.flatnonzero(inside)
            if not len(pi):
                continue
            start = ((t[pi] - m[0, 0]) // 60).astype(np.int64)
            op0 = m[start, 1]
            for gi, (rew, hours) in enumerate(GEO):
                H = int(hours * 60)
                for s, d in enumerate((1, -1)):
                    rfs = rf[pi, s]
                    v = np.isfinite(rfs) & (start + H <= len(m)) & (rfs <= MAX_STOP)
                    if not v.any():
                        continue
                    vi = pi[v]; st = start[v]; atr0 = rfs[v] * op0[v] / 2
                    fill, ex, rsn, o0, risk = simulate(m, st, d, atr0, np.full(len(m), np.nan), 2.0, 0.0, rew, hours)
                    r = (d * (fill - o0) - c * (o0 + fill)) / risk
                    if len(ft):
                        cs = np.r_[0.0, fcum]
                        lo_ = np.searchsorted(ft, m[st, 0], side='right'); hi_ = np.searchsorted(ft, m[ex, 0] + 60, side='right')
                        r = r - d * (cs[hi_] - cs[lo_]) * o0 / risk
                    R[vi, gi, s] = r; HIT[vi, gi, s] = (rsn == 1); RF[vi, gi, s] = risk / o0; HOLD[vi, gi, s] = ex - st + 1
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, t=t, r=R, hit=HIT, rf=RF, hold=HOLD)
    tmp.replace(out)
    return sym


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    syms = [p.stem for p in sorted((ROOT / 'feat').glob('*.npz')) if 'empty' not in np.load(p).files]
    if len(sys.argv) > 1:
        syms = syms[:int(sys.argv[1])]
    with Pool(4) as pool:
        for i, s in enumerate(pool.imap_unordered(job, syms)):
            if i % 20 == 0:
                print(i, s, flush=True)
