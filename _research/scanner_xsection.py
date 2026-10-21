"""Поперечная (относительная) постановка для сканера: сравнение монет друг с другом в каждый момент (21.10.2026).

Вопрос: если не угадывать направление каждой монеты отдельно (FINDINGS §19 — не работает), а ранжировать ~40 монет
друг против друга, есть ли преимущество после издержек вне выборки?

Этапы (данные из scanner_ai_history.py, /home/claude/scanner_hist):
  python scanner_xsection.py panel <root>    # 5m цены/оборот всех монет на общей сетке + funding по 30-мин интервалам
  python scanner_xsection.py g0 <root>       # метки сделки сканера (2 ATR, 2R, 6 ч, без трейлинга) с задержкой 1 бар (5 мин)
  python scanner_xsection.py data <root>     # ранги признаков внутри момента + простые признаки + цели (рыночно-нейтральные)
  python scanner_xsection.py wf <root>       # помесячный walk-forward (4 цели), прогнозы в <root>/xs/wf
  python scanner_xsection.py eval <root> <out.json>  # корзины long/short, сделки сканера на децилях, базовые правила

Исполнение: решение в момент t (каждые 30 мин, по закрытой 5m свече), вход по цене открытия через 1 бар (t+5 мин).
Издержки: 0.07 % (BTC/ETH/SOL/BNB/XRP) / 0.12 % остальные за сторону; фактический funding.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scanner_ai_history import (MAJORS, PROJ_MAJOR, PROJ_OTHER, MAX_STOP, load_minutes, contiguous_chunks,  # noqa: E402
                                load_funding, simulate)

T0 = int(pd.Timestamp("2024-12-01", tz="UTC").timestamp())
T1 = int(pd.Timestamp("2026-10-02", tz="UTC").timestamp())
N5 = (T1 - T0) // 300
N30 = (T1 - T0) // 1800
DELAY = 300                       # задержка исполнения: 1 бар 5m
HS = (1, 4, 24)                   # горизонты, ч
TARGETS = ["y1h", "y4h", "y24h", "yG0"]
EXTRA = ["x_r1h", "x_r4h", "x_r24h", "x_r7d", "x_vsurge24h", "x_vsurge1h", "x_fund", "x_vol24h"]


def syms_of(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "feat").glob("*.npz") if "empty" not in np.load(p).files)


# ---------------------------------------------------------------- этап panel
def panel_job(args):
    root, sym = args
    files = sorted((root / "m1" / sym).glob("*.npy"))
    a = np.concatenate([np.load(p) for p in files])
    a = a[np.unique(a[:, 0], return_index=True)[1]]
    a = a[(a[:, 0] >= T0) & (a[:, 0] < T1)]
    op = np.full(N5, np.nan, np.float32)
    qv = np.zeros(N5, np.float32)
    k = ((a[:, 0] - T0) // 300).astype(np.int64)
    first = a[:, 0] % 300 == 0
    op[k[first]] = a[first, 1]
    np.add.at(qv, k, (a[:, 5] * a[:, 4]).astype(np.float32))
    # funding по 30-мин интервалам удержания [t+5м, t+35м]: событие e попадает в интервал g, где t+5м < e ≤ t+35м
    fund = np.zeros(N30, np.float32)
    fl = np.full(N30, np.nan, np.float32)    # последняя известная ставка к моменту t
    p = root / "funding" / f"{sym}.csv.gz"
    if p.exists():
        d = pd.read_csv(p).dropna()
        e = (d.calc_time.astype(np.int64) // 1000).to_numpy()
        r = d.funding_rate.astype(float).to_numpy()
        g = np.ceil((e - T0 - DELAY) / 1800).astype(np.int64) - 1
        ok = (g >= 0) & (g < N30)
        np.add.at(fund, g[ok], r[ok])
        gk = (e - T0) // 1800   # известна в моменты t ≥ e
        o = np.argsort(e)
        gk, r2 = gk[o], r[o]
        ok = (gk >= 0) & (gk < N30)
        fl[gk[ok]] = r2[ok]
        fl = pd.Series(fl).ffill().to_numpy(np.float32)
    return sym, op, qv, fund, fl


def stage_panel(root: Path):
    syms = syms_of(root)
    out = root / "xs"
    out.mkdir(exist_ok=True)
    OP = np.full((N5, len(syms)), np.nan, np.float32)
    QV = np.zeros((N5, len(syms)), np.float32)
    FU = np.zeros((N30, len(syms)), np.float32)
    FL = np.full((N30, len(syms)), np.nan, np.float32)
    with Pool(4) as pool:
        for s, op, qv, fu, fl in pool.imap_unordered(panel_job, [(root, s) for s in syms]):
            j = syms.index(s)
            OP[:, j], QV[:, j], FU[:, j], FL[:, j] = op, qv, fu, fl
    # пропуски цены — последней известной (после делистинга доходность 0)
    OP = pd.DataFrame(OP).ffill().to_numpy(np.float32)
    np.savez(out / "panel.npz", syms=np.array(syms), op=OP, qv=QV, fund=FU, fund_last=FL)
    print("panel", OP.shape, flush=True)


# ---------------------------------------------------------------- этап g0: сделка сканера с задержкой 1 бар
def g0_job(args):
    root, sym = args
    z = np.load(root / "feat" / f"{sym}.npz")
    t = z["t"]
    names = list(z["names"])
    atrf = z["x"][:, names.index("f_5m_atr_fraction")].astype(float)
    months = sorted({str(pd.Period(m, "M") + dd) for m in pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m").unique()
                     for dd in (-1, 0, 1)})
    a = load_minutes(root, sym, months)
    res = {k: np.full((len(t), 2), np.nan, np.float32) for k in ("gross", "cost_unit", "fund_r", "risk_frac")}
    ft, fcum = load_funding(root, sym)
    H = 360
    for m in contiguous_chunks(a):
        st0 = ((t - m[0, 0]) // 60).astype(np.int64)
        inside = (st0 >= 1) & (st0 + DELAY // 60 + H <= len(m))
        ii = np.flatnonzero(inside)
        if not len(ii):
            continue
        prev_close = m[st0[ii] - 1, 4]
        atr0 = atrf[ii] * prev_close
        start = st0[ii] + DELAY // 60
        valid = np.isfinite(atr0) & (atr0 > 0) & (2 * atr0 / m[start, 1] <= MAX_STOP)
        ii, start, atr0 = ii[valid], start[valid], atr0[valid]
        zero = np.zeros(len(m))
        for s, d in enumerate((1, -1)):
            fill, ex, rsn, op0, risk = simulate(m, start, d, atr0, zero, 2.0, 0.0, 2.0, 6)
            res["gross"][ii, s] = d * (fill - op0) / risk
            res["cost_unit"][ii, s] = (op0 + fill) / risk
            res["risk_frac"][ii, s] = risk / op0
            if len(ft):
                cs = np.r_[0.0, fcum]
                lo_ = np.searchsorted(ft, m[start, 0], side="right")
                hi_ = np.searchsorted(ft, m[ex, 0] + 60, side="right")
                res["fund_r"][ii, s] = -d * (cs[hi_] - cs[lo_]) * op0 / risk
            else:
                res["fund_r"][ii, s] = 0
    c = PROJ_MAJOR if sym in MAJORS else PROJ_OTHER
    r_proj = res["gross"] - c * res["cost_unit"] + res["fund_r"]
    np.savez(root / "xs" / "g0" / f"{sym}.npz", t=t, r_proj=r_proj, risk_frac=res["risk_frac"])
    return sym


def stage_g0(root: Path):
    (root / "xs" / "g0").mkdir(parents=True, exist_ok=True)
    syms = [s for s in syms_of(root) if not (root / "xs" / "g0" / f"{s}.npz").exists()]
    with Pool(4, maxtasksperchild=4) as pool:
        for i, s in enumerate(pool.imap_unordered(g0_job, [(root, s) for s in syms]), 1):
            print("g0", i, len(syms), s, flush=True)


# ---------------------------------------------------------------- этап data
def group_rank(x: np.ndarray, starts: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Процентильный ранг внутри каждого момента (строки отсортированы по времени). NaN остаётся NaN."""
    out = np.empty(x.shape, np.float32)
    for c0 in range(0, x.shape[1], 40):
        df = pd.DataFrame(x[:, c0:c0 + 40])
        out[:, c0:c0 + 40] = df.groupby(key).rank(pct=True).to_numpy(np.float32)
    return out


def demean(v: np.ndarray, key: np.ndarray) -> np.ndarray:
    s = pd.Series(v)
    return (s - s.groupby(key).transform("mean")).to_numpy(np.float32)


def stage_data(root: Path):
    P = np.load(root / "xs" / "panel.npz")
    syms = list(P["syms"])
    OP, QV, FL = P["op"], P["qv"], P["fund_last"]
    parts = []
    for j, sym in enumerate(syms):
        z = np.load(root / "feat" / f"{sym}.npz")
        tu = np.load(root / "feat_turn" / f"{sym}.npy")
        ok = (tu[:, 0] >= 1e7) & (tu[:, 1] >= 30)
        g = np.load(root / "xs" / "g0" / f"{sym}.npz")
        parts.append(dict(t=z["t"][ok], c=np.full(ok.sum(), j, np.int16), x=z["x"][ok],
                          g0=g["r_proj"][ok], g0rf=g["risk_frac"][ok]))
        names = list(z["names"])
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    del parts
    o = np.lexsort((d["c"], d["t"]))
    d = {k: v[o] for k, v in d.items()}
    t, c = d["t"], d["c"].astype(np.int64)
    i5 = ((t - T0) // 300).astype(np.int64)
    i30 = ((t - T0) // 1800).astype(np.int64)
    lp = np.log(OP.astype(np.float64))
    # простые признаки (цены — открытие минуты t = закрытие предыдущей)
    ex = {}
    for name, h in (("x_r1h", 12), ("x_r4h", 48), ("x_r24h", 288), ("x_r7d", 2016)):
        ex[name] = lp[i5, c] - lp[np.maximum(i5 - h, 0), c]
    cq = np.cumsum(np.r_[np.zeros((1, QV.shape[1])), QV.astype(np.float64)], axis=0)
    q24 = cq[i5, c] - cq[np.maximum(i5 - 288, 0), c]
    q1 = cq[i5, c] - cq[np.maximum(i5 - 12, 0), c]
    q7 = cq[i5, c] - cq[np.maximum(i5 - 2016, 0), c]
    ex["x_vsurge24h"] = q24 / (q7 / 7 + 1)
    ex["x_vsurge1h"] = q1 / (q7 / 168 + 1)
    ex["x_fund"] = FL[i30, c]
    r5 = np.diff(lp, axis=0, prepend=np.nan)
    r5 = np.nan_to_num(r5)
    c1 = np.cumsum(np.r_[np.zeros((1, r5.shape[1])), r5], axis=0)
    c2 = np.cumsum(np.r_[np.zeros((1, r5.shape[1])), r5 ** 2], axis=0)
    s1 = c1[i5, c] - c1[np.maximum(i5 - 288, 0), c]
    s2 = c2[i5, c] - c2[np.maximum(i5 - 288, 0), c]
    ex["x_vol24h"] = np.sqrt(np.maximum(s2 / 288 - (s1 / 288) ** 2, 0) * 288)
    del c1, c2, r5, cq
    X = np.column_stack([d["x"], np.column_stack([ex[k] for k in EXTRA]).astype(np.float32)])
    del d["x"]
    key = i30
    print("ранги", X.shape, flush=True)
    R = group_rank(X, None, key)
    del X
    # цели: будущая доходность от t+5м минус среднее по срезу
    Y = {}
    e5 = i5 + 1
    for h in HS:
        f = lp[np.minimum(e5 + 12 * h, len(lp) - 1), c] - lp[e5, c]
        f[e5 + 12 * h >= len(lp)] = np.nan
        Y[f"fwd{h}h"] = f.astype(np.float32)
        Y[f"y{h}h"] = demean(f, key)
    g0 = d["g0"]
    sp = (g0[:, 0] - g0[:, 1]) / 2       # R лонга минус R шорта (пополам)
    Y["yG0"] = demean(sp, key)
    month = pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m").to_numpy().astype("U7")
    np.save(root / "xs" / "R.npy", R)
    np.savez(root / "xs" / "meta.npz", t=t, c=c, i30=i30, month=month, g0=g0, g0rf=d["g0rf"],
             names=np.array(names + EXTRA), ex=np.column_stack([ex[k] for k in EXTRA]).astype(np.float32),
             **Y)
    print("data", len(t), "строк", flush=True)


# ---------------------------------------------------------------- этап wf
MAX_TRAIN = 600_000


def stage_wf(root: Path):
    from sklearn.ensemble import HistGradientBoostingRegressor
    M = dict(np.load(root / "xs" / "meta.npz", allow_pickle=True))
    M["month"] = M["month"].astype("U7")
    R = np.load(root / "xs" / "R.npy", mmap_mode="r")
    t, month = M["t"], M["month"]
    months = sorted(set(month))
    test_months = months[3:]
    wd = root / "xs" / "wf"
    wd.mkdir(exist_ok=True)
    horizon = {"y1h": 3600, "y4h": 4 * 3600, "y24h": 86400, "yG0": DELAY + 6 * 3600}
    for tg in TARGETS:
        y_all = M[tg]
        for mo in test_months:
            ck = wd / f"{tg}_{mo}.npy"
            if ck.exists():
                continue
            t0 = time.time()
            ms = pd.Timestamp(mo + "-01", tz="UTC").timestamp()
            tr = np.flatnonzero(np.isfinite(y_all) & (t + DELAY + horizon[tg] < ms - 86400))
            rng = np.random.default_rng(11)
            if len(tr) > MAX_TRAIN:
                tr = np.sort(rng.choice(tr, MAX_TRAIN, replace=False))
            y = y_all[tr].astype(float)
            lo, hi = np.quantile(y, [0.01, 0.99])
            y = np.clip(y, lo, hi)
            Xtr = np.asarray(R[tr], dtype=np.float32)
            reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
                                                min_samples_leaf=500, l2_regularization=10, early_stopping=False,
                                                random_state=7).fit(Xtr, y)
            del Xtr
            te = np.flatnonzero(month == mo)
            p = reg.predict(np.asarray(R[te], dtype=np.float32)).astype(np.float32)
            np.save(ck, p)
            print(tg, mo, len(tr), f"{time.time() - t0:.0f} с", flush=True)


# ---------------------------------------------------------------- этап eval
def cost_vec(syms):
    return np.array([PROJ_MAJOR if s in MAJORS else PROJ_OTHER for s in syms])


def score_panel(M, vals, n_coins):
    S = np.full((N30, n_coins), np.nan, np.float32)
    S[M["i30"], M["c"]] = vals
    return S


def basket(S, RET, FUND, cost, vol, k, H, weight, mask_rows):
    """Корзина long top-k / short bottom-k по счёту S (NaN — вне вселенной), транши на H часов (новый транш каждые 30 мин),
    капитал = 1, лонг 0.5 / шорт 0.5. Возвращает P&L по 30-мин интервалам и вклад монет."""
    n = int(H * 2)
    T, C = S.shape
    Wt = np.zeros((T, C), np.float32)
    ok_rows = np.flatnonzero(mask_rows & (np.isfinite(S).sum(1) >= 2 * k + 4))
    Sv = S[ok_rows]
    filled = np.where(np.isfinite(Sv), Sv, np.nan)
    order = np.argsort(np.where(np.isfinite(filled), filled, -np.inf), axis=1)  # возрастание, NaN в начале
    cnt = np.isfinite(filled).sum(1)
    rr = np.arange(len(ok_rows))[:, None]
    top = order[:, -k:]
    bot_pos = (C - cnt)[:, None] + np.arange(k)[None, :]
    bot = np.take_along_axis(order, bot_pos, axis=1)
    if weight == "eq":
        wl = np.full((len(ok_rows), k), 0.5 / k)
        ws = wl.copy()
    else:
        iv = 1 / np.maximum(vol[ok_rows], 1e-4)
        il, is_ = np.take_along_axis(iv, top, 1), np.take_along_axis(iv, bot, 1)
        il, is_ = np.nan_to_num(il, nan=np.nanmedian(iv)), np.nan_to_num(is_, nan=np.nanmedian(iv))
        wl = 0.5 * il / il.sum(1, keepdims=True)
        ws = 0.5 * is_ / is_.sum(1, keepdims=True)
    tgt = np.zeros((len(ok_rows), C), np.float32)
    tgt[rr, top] = wl
    tgt[rr, bot] -= ws
    Wt[ok_rows] = tgt
    # транши: позиция = среднее целевых весов за последние n решений
    cs = np.cumsum(np.r_[np.zeros((1, C), np.float32), Wt], axis=0, dtype=np.float64)
    idx = np.arange(T)
    W = (cs[idx + 1] - cs[np.maximum(idx + 1 - n, 0)]) / n
    dW = np.abs(np.diff(np.r_[np.zeros((1, C)), W], axis=0))
    pnl_c = W * RET - dW * cost[None, :] - W * FUND
    pnl = pnl_c.sum(1)
    turn = dW.sum(1)
    return pnl, pnl_c, turn, Wt


def stats_daily(pnl, t30, pnl_c=None, syms=None, extra=None):
    day = pd.Series(pnl).groupby(t30 // 86400).sum()
    day = day[day.index >= 0]
    mu, sd = day.mean(), day.std()
    eq = day.cumsum()
    dd = float((eq - eq.cummax()).min())
    yr = pd.Series(day.values, index=pd.to_datetime(day.index * 86400, unit="s"))
    by_year = {str(y): round(float(v.mean() * 365 * 100), 1) for y, v in yr.groupby(yr.index.year)}
    mon = yr.groupby(yr.index.strftime("%Y-%m")).sum()
    best5 = day.sort_values(ascending=False).iloc[5:]
    res = dict(days=int(len(day)), pct_day=round(float(mu * 100), 4), pct_year=round(float(mu * 365 * 100), 1),
               sharpe=round(float(mu / sd * np.sqrt(365)), 2) if sd > 0 else 0.0,
               t=round(float(mu / sd * np.sqrt(len(day))), 2) if sd > 0 else 0.0,
               max_dd_pct=round(dd * 100, 1), by_year_pct=by_year,
               months_pos=f"{int((mon > 0).sum())}/{len(mon)}",
               pct_year_wo_best5days=round(float(best5.sum() / len(day) * 365 * 100), 1))
    if pnl_c is not None:
        tot = pnl_c.sum(0)
        top3 = np.argsort(-tot)[:3]
        res["top3_coins"] = [syms[j] for j in top3]
        res["pct_year_wo_top3_coins"] = round(float((pnl.sum() - tot[top3].sum()) / len(day) * 365 * 100), 1)
    if extra:
        res.update(extra)
    return res


def stage_eval(root: Path, out: Path):
    P = np.load(root / "xs" / "panel.npz")
    syms = list(P["syms"])
    C = len(syms)
    OP = P["op"].astype(np.float64)
    # доходность интервала [t+5м, t+35м] для решения в t
    i_in = np.arange(N30) * 6 + 1
    i_out = np.minimum(i_in + 6, N5 - 1)
    RET = np.nan_to_num(OP[i_out] / OP[i_in] - 1).astype(np.float32)
    FUND = P["fund"]
    del OP
    cost = cost_vec(syms)
    M = dict(np.load(root / "xs" / "meta.npz", allow_pickle=True))
    M["month"] = M["month"].astype("U7")
    t30 = T0 + np.arange(N30) * 1800
    month30 = pd.to_datetime(t30, unit="s", utc=True).strftime("%Y-%m").to_numpy()
    months = sorted(set(M["month"]))
    test_months = months[3:]
    test_rows = np.isin(month30, test_months)
    names = list(M["names"])
    vol = score_panel(M, M["ex"][:, EXTRA.index("x_vol24h")], C)
    res = dict(rows=int(len(M["t"])), coins=C, test_months=f"{test_months[0]}..{test_months[-1]}",
               note="капитал 1: лонг 0.5 + шорт 0.5 (плечо 1x по сумме позиций)")

    # прогнозы ML
    scores = {}
    te_mask = np.isin(M["month"], test_months)
    for tg in TARGETS:
        p = np.full(len(M["t"]), np.nan, np.float32)
        for mo in test_months:
            f = root / "xs" / "wf" / f"{tg}_{mo}.npy"
            if f.exists():
                p[M["month"] == mo] = np.load(f)
        scores[f"ML_{tg}"] = p
    # базовые правила без ML: относительный моментум (+) и разворот (−)
    for nm in ("x_r1h", "x_r4h", "x_r24h", "x_r7d"):
        v = M["ex"][:, EXTRA.index(nm)]
        scores[f"mom_{nm[2:]}"] = v
        scores[f"rev_{nm[2:]}"] = -v

    # информационный коэффициент (ранговая корреляция счёта с будущей относительной доходностью) вне выборки
    ic = {}
    key = M["i30"]
    for sn, v in scores.items():
        ic[sn] = {}
        for h in HS:
            f = M[f"fwd{h}h"]
            ok = te_mask & np.isfinite(v) & np.isfinite(f)
            df = pd.DataFrame(dict(k=key[ok], s=v[ok], f=f[ok]))
            gk = df.groupby("k")
            df["s"] = gk.s.rank()
            df["f"] = gk.f.rank()
            df["s"] -= df.groupby("k").s.transform("mean")
            df["f"] -= df.groupby("k").f.transform("mean")
            a = pd.DataFrame(dict(k=df.k, sf=df.s * df.f, ss=df.s ** 2, ff=df.f ** 2)).groupby("k").sum()
            per = (a.sf / np.sqrt(a.ss * a.ff)).replace([np.inf, -np.inf], np.nan).dropna()
            dd = per.groupby(per.index * 1800 // 86400).mean()
            ic[sn][f"{h}h"] = dict(mean=round(float(per.mean()), 4), t_daily=round(float(dd.mean() / dd.std() * np.sqrt(len(dd))), 2))
    res["ic_oos"] = ic
    print("IC готово", flush=True)

    # (a) корзины
    res["baskets"] = {}
    store_daily = {}
    for sn, v in scores.items():
        S = score_panel(M, v, C)
        for H in ((1, 4, 24) if sn.startswith("ML") else (1, 4, 24, 72, 168)):
            for k in (3, 5, 8):
                for w in ("eq", "invvol"):
                    pnl, pnl_c, turn, Wt = basket(S, RET, FUND, cost, vol, k, H, w, test_rows)
                    # сравниваем на одном окне: месяцы теста (для правил без ML — то же окно)
                    m = test_rows
                    key2 = f"{sn}|H{H}|k{k}|{w}"
                    r = stats_daily(pnl[m], t30[m], pnl_c[m], syms,
                                    dict(turnover_per_day=round(float(turn[m].sum() / (m.sum() / 48)), 2)))
                    res["baskets"][key2] = r
                    if w == "eq" and k == 5:
                        store_daily[key2] = pd.Series(pnl[m]).groupby(t30[m] // 86400).sum()
        print("корзины", sn, flush=True)
    # без издержек — для понимания, есть ли сигнал до комиссий (k=5, eq)
    res["baskets_no_cost"] = {}
    for sn, v in scores.items():
        S = score_panel(M, v, C)
        for H in ((1, 4, 24) if sn.startswith("ML") else (1, 4, 24, 72, 168)):
            pnl, pnl_c, turn, _ = basket(S, RET, np.zeros_like(FUND), np.zeros(C), vol, 5, H, "eq", test_rows)
            m = test_rows
            res["baskets_no_cost"][f"{sn}|H{H}|k5|eq"] = stats_daily(pnl[m], t30[m])
    print("без издержек готово", flush=True)

    # (b) сделка сканера (2 ATR, 2R, 6 ч, задержка 1 бар) только на верхнем/нижнем дециле счёта
    res["scanner_deciles"] = {}
    g0, g0rf = M["g0"], M["g0rf"]
    month = M["month"]
    for sn, v in scores.items():
        ok = te_mask & np.isfinite(v)
        df = pd.DataFrame(dict(k=key[ok], s=v[ok], i=np.flatnonzero(ok)))
        q = df.groupby("k").s.rank(pct=True)
        out_ = {}
        for side, sel in (("long_top10", q >= 0.9), ("short_bot10", q <= 0.1)):
            ii = df.i[sel].to_numpy()
            s = 0 if side.startswith("long") else 1
            r = g0[ii, s]
            pct = r * g0rf[ii, s] * 100
            good = np.isfinite(pct)
            ii, r, pct = ii[good], r[good], pct[good]
            tt = M["t"][ii]
            day = pd.Series(pct).groupby(tt // 86400).mean()
            yr = pd.Series(pct).groupby(month[ii]).mean()
            by_sym = pd.Series(pct).groupby(M["c"][ii]).sum().sort_values(ascending=False)
            wo3 = ~np.isin(M["c"][ii], by_sym.index[:3])
            out_[side] = dict(n=int(len(r)), mean_R=round(float(r.mean()), 4), mean_pct=round(float(pct.mean()), 4),
                              win=round(float((r > 0).mean()), 3),
                              t_daily=round(float(day.mean() / day.std() * np.sqrt(len(day))), 2),
                              months_pos=f"{int((yr > 0).sum())}/{len(yr)}",
                              by_year_pct={y: round(float(pd.Series(pct)[pd.Series(month[ii]).str[:4] == y].mean()), 4)
                                           for y in ("2025", "2026")},
                              mean_pct_wo_top3_coins=round(float(pct[wo3].mean()), 4))
        res["scanner_deciles"][sn] = out_
    # без отбора: все точки, лонг и шорт
    ok = te_mask
    for s, nm in ((0, "all_long"), (1, "all_short")):
        pct = g0[ok, s] * g0rf[ok, s] * 100
        res["scanner_deciles"].setdefault("no_selection", {})[nm] = dict(n=int(np.isfinite(pct).sum()),
                                                                         mean_pct=round(float(np.nanmean(pct)), 4),
                                                                         mean_R=round(float(np.nanmean(g0[ok, s])), 4))
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pd.DataFrame(store_daily).to_csv(out.with_suffix(".daily.csv.gz"), float_format="%.6g")
    print("готово", flush=True)


# ---------------------------------------------------------------- этап extra: доп. проверки лучших вариантов
def stage_extra(root: Path, out: Path):
    P = np.load(root / "xs" / "panel.npz")
    syms = list(P["syms"])
    C = len(syms)
    OP = P["op"].astype(np.float64)
    i_in = np.arange(N30) * 6 + 1
    RET = np.nan_to_num(OP[np.minimum(i_in + 6, N5 - 1)] / OP[i_in] - 1).astype(np.float32)
    FUND = P["fund"]
    del OP
    cost = cost_vec(syms)
    M = dict(np.load(root / "xs" / "meta.npz", allow_pickle=True))
    M["month"] = M["month"].astype("U7")
    t30 = T0 + np.arange(N30) * 1800
    month30 = pd.to_datetime(t30, unit="s", utc=True).strftime("%Y-%m").to_numpy()
    months = sorted(set(M["month"]))
    test = np.isin(month30, months[3:])
    full = np.isin(month30, months)
    vol = score_panel(M, M["ex"][:, EXTRA.index("x_vol24h")], C)
    p24 = np.full(len(M["t"]), np.nan, np.float32)
    for mo in months[3:]:
        p24[M["month"] == mo] = np.load(root / "xs" / "wf" / f"y24h_{mo}.npy")
    res = json.loads(out.read_text())
    ex = {}
    cfg = [("mom_r7d", M["ex"][:, EXTRA.index("x_r7d")], full, H, k, w) for H in (72, 168) for k in (3, 5, 8) for w in ("eq", "invvol")]
    cfg += [("ML_y24h", p24, test, H, k, w) for H in (72, 168) for k in (3, 5, 8) for w in ("eq",)]
    for nm, v, mask, H, k, w in cfg:
        S = score_panel(M, v, C)
        pnl, pnl_c, turn, _ = basket(S, RET, FUND, cost, vol, k, H, w, mask)
        r = stats_daily(pnl[mask], t30[mask], pnl_c[mask], syms)
        day = pd.Series(pnl[mask]).groupby(t30[mask] // 86400).sum()
        mon = day.groupby(pd.to_datetime(day.index * 86400, unit="s").strftime("%Y-%m")).sum()
        r["by_month_pct"] = {m_: round(float(x * 100), 1) for m_, x in mon.items()}
        r["window"] = "2025-01..2026-09" if mask is full else "2025-04..2026-09"
        ex[f"{nm}|H{H}|k{k}|{w}"] = r
    res["extra"] = ex
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k_, r in ex.items():
        print(k_, r["window"], r["pct_year"], r["sharpe"], r["t"], r["max_dd_pct"], r["by_year_pct"], r["months_pos"],
              r["pct_year_wo_best5days"], r["pct_year_wo_top3_coins"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    mode, root = sys.argv[1], Path(sys.argv[2])
    if mode in ("eval", "extra"):
        dict(eval=stage_eval, extra=stage_extra)[mode](root, Path(sys.argv[3]))
    else:
        dict(panel=stage_panel, g0=stage_g0, data=stage_data, wf=stage_wf)[mode](root)
