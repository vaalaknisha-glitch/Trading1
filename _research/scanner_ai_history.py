"""Проверка ИИ входа сканера на большой истории без ошибки выжившего (20.10.2026).

Вопрос: даёт ли модель входа сканера (те же 243 признака build(), тот же HistGradientBoostingRegressor,
та же цель — чистый R сделки) преимущество после издержек вне выборки при разной геометрии сделки.

Этапы:
  python scanner_ai_history.py features <root> <universe.csv>   # признаки + метки по монетам (возобновляемо)
  python scanner_ai_history.py wf <root> <out.json>               # помесячный walk-forward и отчёт

Данные: <root>/m1/SYM/SYM-YYYY-MM.npy (scanner_hist_download.py), <root>/funding/SYM.csv.gz.
Метки повторяют action_learning.history_episode + experience.advance/close_r (вход по открытию минуты
после закрытия 5m свечи, при неоднозначной минуте сначала стоп, трейлинг по закрытию минуты),
но посчитаны векторно по всем точкам решения сразу.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

TG = Path(__file__).resolve().parents[1] / "TradeGuard"
sys.path.insert(0, str(TG))

FEE, SLIP = 0.0005, 0.0002            # сканер, за сторону
MAJORS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"}
PROJ_MAJOR, PROJ_OTHER = 0.0007, 0.0012  # правила проекта, за сторону (комиссия + проскальзывание)
MAX_STOP = 0.08
WARMUP_DAYS = 8                        # EMA200 на 1h требует ~8.3 сут; сканер берёт 3 сут
MAX_FILL_GAP = 10                      # пропуски до 10 мин заполняются плоскими свечами, длиннее — разрыв

# name: (atr источник, множитель стопа, множитель трейлинга, цель R (inf = нет), удержание, ч)
GEOMS = {
    "G0_2atr5m_2R_6h": ("5m", 2.0, 2.0, 2.0, 6),
    "G1_3atr5m_2R_6h": ("5m", 3.0, 2.0, 2.0, 6),
    "G2_4atr5m_2R_6h": ("5m", 4.0, 2.0, 2.0, 6),
    "G3_2atr5m_trail_12h": ("5m", 2.0, 2.0, np.inf, 12),
    "G4a_1atr1h_2R_24h": ("1h", 1.0, 1.0, 2.0, 24),
    "G4b_1.5atr1h_2R_24h": ("1h", 1.5, 1.5, 2.0, 24),
}
# Те же геометрии без трейлинга (чистый стоп + цель/время) — сравнение с логикой experience.advance.
for _n, _g in list(GEOMS.items()):
    GEOMS[_n + "_fix"] = (_g[0], _g[1], 0.0, _g[3], _g[4])
GN = list(GEOMS)


# ---------------------------------------------------------------- данные
def load_minutes(root: Path, sym: str, months: list[str]) -> np.ndarray | None:
    parts = []
    for m in months:
        p = root / "m1" / sym / f"{sym}-{m}.npy"
        if p.exists():
            parts.append(np.load(p))
    if not parts:
        return None
    a = np.concatenate(parts)
    a = a[np.unique(a[:, 0], return_index=True)[1]]
    return a


def contiguous_chunks(a: np.ndarray) -> list[np.ndarray]:
    """Заполнить короткие пропуски плоскими свечами (объём 0), разрезать по длинным; начало — на границе часа."""
    t = a[:, 0]
    gap = np.diff(t) // 60 - 1
    cuts = np.flatnonzero(gap > MAX_FILL_GAP) + 1
    out = []
    for seg in np.split(a, cuts):
        if len(seg) < 2:
            continue
        full_t = np.arange(seg[0, 0], seg[-1, 0] + 60, 60)
        pos = ((seg[:, 0] - seg[0, 0]) // 60).astype(int)
        f = np.full((len(full_t), 8), np.nan)
        f[pos] = seg
        f[:, 0] = full_t
        miss = np.isnan(f[:, 4])
        if miss.any():
            idx = np.where(~miss, np.arange(len(f)), 0)
            np.maximum.accumulate(idx, out=idx)
            prev_close = f[idx, 4]
            for j in (1, 2, 3, 4):
                f[miss, j] = prev_close[miss]
            f[miss, 5:] = 0.0
        first = np.flatnonzero(f[:, 0] % 3600 == 0)
        if not len(first):
            continue
        f = f[first[0]:]
        if len(f) >= (WARMUP_DAYS + 2) * 1440:
            out.append(f)
    return out


def load_funding(root: Path, sym: str) -> tuple[np.ndarray, np.ndarray]:
    p = root / "funding" / f"{sym}.csv.gz"
    if not p.exists():
        return np.array([]), np.array([])
    d = pd.read_csv(p).dropna()
    if d.empty:
        return np.array([]), np.array([])
    ft = (d.calc_time.astype(np.int64) // 60_000 * 60).to_numpy(float)
    o = np.argsort(ft)
    fr = d.funding_rate.astype(float).to_numpy()[o]
    ft = ft[o]
    return ft, np.cumsum(fr)


def atr_per_minute(m: np.ndarray, known: np.ndarray, frac_col: np.ndarray) -> np.ndarray:
    """ATR в цене, как в history_episode: пересчитывается только при появлении новой 5m строки признаков
    (доля ATR этой строки × закрытие минуты, на которой она появилась), между строками не меняется."""
    first = np.r_[True, known[1:] != known[:-1]]
    pos = np.where(first, np.arange(len(m)), 0)
    np.maximum.accumulate(pos, out=pos)
    fr = np.where(known >= 0, frac_col[np.maximum(known, 0)], np.nan)
    return fr * m[pos, 4]


# ---------------------------------------------------------------- симуляция (как history_episode + advance)
def simulate(m: np.ndarray, start: np.ndarray, d: int, atr0: np.ndarray, cur_frac: np.ndarray,
             k: float, trail: float, reward: float, hours: float):
    """m — непрерывные минуты; start — индексы минут входа; cur_frac[i] — ATR (в цене), действующий на закрытии минуты i.
    Возвращает (fill_raw, exit_minute_index, reason, entry_raw, risk). reason: 0 стоп, 1 цель, 2 время, 3 стоп (неоднозн.)."""
    H = int(hours * 60)
    n = len(start)
    op0 = m[start, 1]
    entry = op0 * (1 + d * SLIP)
    risk = k * atr0
    stop = entry - d * risk
    target = entry + d * reward * risk if np.isfinite(reward) else np.full(n, np.inf * d)
    best = entry.copy()
    fill = np.full(n, np.nan)
    ex = np.full(n, -1, dtype=np.int64)
    reason = np.full(n, -1, dtype=np.int8)
    act = np.arange(n)
    for j in range(H):
        if not len(act):
            break
        r = start[act] + j
        op, hi, lo, cl = m[r, 1], m[r, 2], m[r, 3], m[r, 4]
        st, tg = stop[act], target[act]
        if d == 1:
            hs, ht = lo <= st, hi >= tg
            f_stop = np.minimum(op, st)
        else:
            hs, ht = hi >= st, lo <= tg
            f_stop = np.maximum(op, st)
        done = np.zeros(len(act), bool)
        # стоп первым
        i = hs
        fill[act[i]] = f_stop[i]
        reason[act[i]] = np.where(ht[i], 3, 0)
        done |= i
        i = ~done & ht
        fill[act[i]] = tg[i]
        reason[act[i]] = 1
        done |= i
        # advance на закрытии минуты
        ca = cur_frac[r].copy()
        bad = ~np.isfinite(ca) | (ca <= 0)
        ca[bad] = atr0[act][bad]
        rs = ~done & (d * (cl - st) <= 0)
        rt = ~done & ~rs & (d * (cl - tg) >= 0)
        rtime = ~done & ~rs & ~rt & (j + 1 >= H)
        for msk, code in ((rs, 0), (rt, 1), (rtime, 2)):
            fill[act[msk]] = cl[msk]
            reason[act[msk]] = code
            done |= msk
        ex[act[done]] = r[done]
        keep = ~done
        a2 = act[keep]
        clk = cl[keep]
        b = best[a2]
        b = np.maximum(b, clk) if d == 1 else np.minimum(b, clk)
        best[a2] = b
        if trail <= 0:
            act = a2
            continue
        on = d * (clk - entry[a2]) >= risk[a2]
        cand = b - d * trail * ca[keep]
        s_old = stop[a2]
        s_new = np.maximum(s_old, cand) if d == 1 else np.minimum(s_old, cand)
        stop[a2] = np.where(on, s_new, s_old)
        act = a2
    return fill, ex, reason, op0, risk


def close_r(fill, entry_slipped, d, risk):
    exit_price = fill * (1 - d * SLIP)
    return (d * (exit_price - entry_slipped) - (entry_slipped + exit_price) * FEE) / risk


# ---------------------------------------------------------------- этап 1: признаки и метки
def coin_job(args) -> str:
    root, sym, months = args
    out = root / "feat" / f"{sym}.npz"
    if out.exists():
        return f"{sym} skip"
    from backend.ada_bot.evolution.features import build
    t0 = time.time()
    need = set()
    for mo in months:
        p = pd.Period(mo, "M")
        need |= {str(p - 1), mo, str(p + 1)}
    a = load_minutes(root, sym, sorted(need))
    res = []
    names = None
    if a is not None:
        ft, fcum = load_funding(root, sym)
        for m in contiguous_chunks(a):
            times, x, nm, _ = build(m)
            names = nm
            mon = pd.to_datetime(times, unit="s", utc=True).strftime("%Y-%m")
            ok = (times % 1800 == 0) & np.isin(mon, list(months)) & (times >= m[0, 0] + WARMUP_DAYS * 86400)
            idx = np.flatnonzero(ok)
            if not len(idx):
                continue
            start = ((times[idx] - m[0, 0]) // 60).astype(np.int64)  # минута с open_time == t
            known = np.searchsorted(times, m[:, 0] + 60, side="right") - 1
            c5, c1 = names.index("f_5m_atr_fraction"), names.index("f_1h_atr_fraction")
            frac = {}
            for key, col in (("5m", c5), ("1h", c1)):
                frac[key] = atr_per_minute(m, known, x[:, col])
            prev_close = m[start - 1, 4]
            G = len(GN)
            lab = {k: np.full((len(idx), G, 2), np.nan, dtype=np.float32) for k in
                   ("r_scan", "gross_r", "cost_unit", "fund_r", "risk_frac", "hold_min")}
            reason = np.full((len(idx), G, 2), -1, dtype=np.int8)
            for g, name in enumerate(GN):
                src, k, trail, reward, hours = GEOMS[name]
                atr0 = x[idx, c5 if src == "5m" else c1] * prev_close
                H = int(hours * 60)
                valid = np.isfinite(atr0) & (atr0 > 0) & (start + H <= len(m)) & (k * atr0 / m[start, 1] <= MAX_STOP)
                vi = np.flatnonzero(valid)
                if not len(vi):
                    continue
                for s, d in enumerate((1, -1)):
                    fill, ex, rsn, op0, risk = simulate(m, start[vi], d, atr0[vi], frac[src], k, trail, reward, hours)
                    entry_s = op0 * (1 + d * SLIP)
                    lab["r_scan"][vi, g, s] = close_r(fill, entry_s, d, risk)
                    lab["gross_r"][vi, g, s] = d * (fill - op0) / risk
                    # издержки в R на единицу ставки за сторону: (вход + выход) / риск
                    lab["cost_unit"][vi, g, s] = (op0 + fill) / risk
                    lab["risk_frac"][vi, g, s] = risk / op0
                    lab["hold_min"][vi, g, s] = ex - start[vi] + 1
                    reason[vi, g, s] = rsn
                    if len(ft):
                        t_in = m[start[vi], 0]
                        t_out = m[ex, 0] + 60
                        lo_ = np.searchsorted(ft, t_in, side="right")
                        hi_ = np.searchsorted(ft, t_out, side="right")
                        cs = np.r_[0.0, fcum]
                        fsum = cs[hi_] - cs[lo_]
                        # лонг платит положительный funding: −d·rate·цена/риск
                        lab["fund_r"][vi, g, s] = -d * fsum * op0 / risk
                    else:
                        lab["fund_r"][vi, g, s] = 0.0
            res.append(dict(t=times[idx], x=x[idx].astype(np.float32), reason=reason, **lab))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not res:
        np.savez(out, empty=np.array([1]))
        return f"{sym} пусто"
    cat = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, names=np.array(names), **cat)
    os.replace(tmp, out)
    return f"{sym} {len(cat['t'])} точек {time.time() - t0:.0f} с"


def stage_features(root: Path, uni_path: str) -> None:
    uni = pd.read_csv(uni_path)
    jobs = [(root, s, sorted(g.month)) for s, g in uni.groupby("sym")]
    # крупные задачи первыми
    jobs.sort(key=lambda j: -len(j[2]))
    with Pool(4, maxtasksperchild=4) as pool:
        for i, r in enumerate(pool.imap_unordered(coin_job, jobs), 1):
            print(i, "/", len(jobs), r, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mode, root = sys.argv[1], Path(sys.argv[2])
    if mode == "features":
        stage_features(root, sys.argv[3])
    elif mode == "wf":
        from scanner_ai_wf import stage_wf
        stage_wf(root, Path(sys.argv[3]))


# ---------------------------------------------------------------- оборот 24 ч в точках решения (фильтр сканера min_turnover)
def turnover_job(args) -> str:
    root, sym = args
    f = root / "feat" / f"{sym}.npz"
    out = root / "feat_turn" / f"{sym}.npy"
    if out.exists():
        return "skip"
    z = np.load(f)
    if "empty" in z.files:
        return "empty"
    t = z["t"]
    files = sorted((root / "m1" / sym).glob("*.npy"))
    a = np.concatenate([np.load(p) for p in files])
    a = a[np.unique(a[:, 0], return_index=True)[1]]
    q = a[:, 5] * a[:, 4]
    cs = np.r_[0.0, np.cumsum(q)]
    # оборот за 1440 минут, закрывшихся к моменту t (минуты с open_time в [t-86400, t))
    lo = np.searchsorted(a[:, 0], t - 86400)
    hi = np.searchsorted(a[:, 0], t)
    act = np.r_[0, np.cumsum(a[:, 5] > 0)]
    lo1 = np.searchsorted(a[:, 0], t - 3600)
    # минут с ненулевым объёмом из последних 60 (после делистинга Binance отдаёт «замороженные» свечи)
    active60 = act[hi] - act[lo1]
    out.parent.mkdir(exist_ok=True)
    np.save(out, np.column_stack([cs[hi] - cs[lo], active60]).astype(np.float64))
    return "ok"


def stage_turnover(root: Path) -> None:
    syms = [p.stem for p in (root / "feat").glob("*.npz")]
    with Pool(4) as pool:
        print(pd.Series(pool.map(turnover_job, [(root, s) for s in syms])).value_counts().to_dict())


if __name__ == "__main__" and sys.argv[1] == "turnover":
    stage_turnover(Path(sys.argv[2]))
