"""Walk-forward модели входа сканера по геометриям (часть scanner_ai_history.py, 20.10.2026).

Модель как в action_learning.fit_head: HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, min_samples_leaf=60,
l2=10, lr=.06), один регрессор на обе стороны (признаки + сторона + close_r на входе, как vector()), веса 1/число точек
с тем же временем открытия. Цель — чистый R с издержками сканера. Переобучение каждый месяц на всём прошлом
(выход сделки раньше начала месяца минус 24 ч), тест — следующий месяц, минимум 3 месяца обучения.
Сделка: лучшая сторона, прогноз > 0; отдельно — верхние 10 % прогнозов месяца.
Сокращённый набор: 25 признаков, отобранных только по обучающим данным (ранговая корреляция с R лонга−шорта
и с R лонга+шорта, без дублей с |r|>0.9).
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from scanner_ai_history import GN, MAJORS, PROJ_MAJOR, PROJ_OTHER, SLIP, FEE

MODEL_G = [g for g in GN if not g.endswith("_fix")]
MIN_STOPS = [0.010, 0.012, 0.015]
N_SMALL = 25
D: dict = {}


def load(root: Path) -> dict:
    parts, names = [], None
    for p in sorted((root / "feat").glob("*.npz")):
        z = np.load(p)
        if "empty" in z.files:
            continue
        names = list(z["names"])
        sym = p.stem
        part = {k: z[k] for k in z.files if k != "names"}
        # фильтр сканера: оборот за 24 ч ≥ 10 млн USDT; плюс ≥30 минут с объёмом из последних 60 (без «замороженных» свечей)
        tu = np.load(root / "feat_turn" / f"{sym}.npy")
        ok = (tu[:, 0] >= 1e7) & (tu[:, 1] >= 30)
        part = {k: v[ok] for k, v in part.items()}
        parts.append(dict(sym=np.full(ok.sum(), sym), **part))
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    o = np.argsort(d["t"], kind="stable")
    d = {k: v[o] for k, v in d.items()}
    d["names"] = names
    import gc, ctypes
    del parts
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    d["month"] = pd.to_datetime(d["t"], unit="s", utc=True).strftime("%Y-%m").to_numpy()
    c = np.where(np.isin(d["sym"], list(MAJORS)), PROJ_MAJOR, PROJ_OTHER).astype(np.float32)
    # чистый R по правилам проекта: грубый R − ставка·(вход+выход)/риск + funding
    d["r_proj"] = d["gross_r"] - c[:, None, None] * d["cost_unit"] + d["fund_r"]
    return d


def model():
    return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=10,
                                         learning_rate=.06, early_stopping=False, random_state=42018)


def design(idx: np.ndarray, g: int, side: int, cols, out: np.ndarray | None = None) -> np.ndarray:
    """Строки модели (float64, как внутри sklearn): признаки + сторона + close_r на входе."""
    cols = list(range(D["x"].shape[1])) if cols is None else list(cols)
    if out is None:
        out = np.empty((len(idx), len(cols) + 2))
    for k0 in range(0, len(idx), 200_000):
        sl = idx[k0:k0 + 200_000]
        out[k0:k0 + len(sl), :len(cols)] = D["x"][sl][:, cols]
    out[:, len(cols)] = 1.0 if side == 0 else -1.0
    rf = D["risk_frac"][idx, g, side]
    out[:, len(cols) + 1] = -2 * (FEE + SLIP) / rf  # close_r(p, цена входа) = −(комиссии+проскальзывание)/риск
    return out


def train_rows(g: int, month_start: float):
    t = D["t"]
    rows, ys, xs_side = [], [], []
    for s in (0, 1):
        y = D["r_scan"][:, g, s]
        end = t + D["hold_min"][:, g, s] * 60
        ok = np.isfinite(y) & (end < month_start - 86400)
        rows.append(np.flatnonzero(ok))
    return rows


def select_features(rows, g) -> list[int]:
    """25 признаков только по обучению: ранговая корреляция с (R_long − R_short) и (R_long + R_short)."""
    both = np.intersect1d(rows[0], rows[1])
    if len(both) > 300_000:
        both = np.random.default_rng(0).choice(both, 300_000, replace=False)
    x = pd.DataFrame(D["x"][both])
    yl, ys = D["r_scan"][both, g, 0], D["r_scan"][both, g, 1]
    rx = x.rank(pct=True)
    score = []
    for y in (yl - ys, yl + ys):
        ry = pd.Series(y).rank(pct=True)
        score.append(rx.corrwith(ry).abs().fillna(0).to_numpy())
    score = np.maximum(*score)
    chosen = []
    for j in np.argsort(-score):
        if len(chosen) >= N_SMALL:
            break
        if rx[j].isna().mean() > 0.5:
            continue
        if any(abs(rx[j].corr(rx[k])) > 0.9 for k in chosen):
            continue
        chosen.append(int(j))
    return chosen


MAX_TRAIN = 1_200_000  # строк (точка×сторона); больше — равномерная случайная выборка точек (память 15 ГБ)


def fit_predict(rows, g, test_idx, cols):
    rng = np.random.default_rng(7)
    n_all = len(rows[0]) + len(rows[1])
    if n_all > MAX_TRAIN:
        rows = [np.sort(rng.choice(r, int(len(r) * MAX_TRAIN / n_all), replace=False)) for r in rows]
    base = list(range(D["x"].shape[1])) if cols is None else list(cols)
    # постоянные столбцы убираются по обучению до сборки матрицы (лишняя копия X не помещается в память)
    smp = D["x"][np.sort(rng.choice(rows[0], min(len(rows[0]), 200_000), replace=False))][:, base]
    use = [c for j, c in enumerate(base) if np.isfinite(smp[:, j]).sum() > 1 and np.nanmin(smp[:, j]) != np.nanmax(smp[:, j])]
    X = np.empty((len(rows[0]) + len(rows[1]), len(use) + 2))
    design(rows[0], g, 0, use, X[:len(rows[0])])
    design(rows[1], g, 1, use, X[len(rows[0]):])
    y = np.concatenate([D["r_scan"][rows[s], g, s] for s in (0, 1)])
    opened = np.concatenate([D["t"][rows[s]] for s in (0, 1)])
    _, inv, cnt = np.unique(opened, return_inverse=True, return_counts=True)
    w = 1 / cnt[inv]
    w *= len(w) / w.sum()
    reg = model().fit(X, y, sample_weight=w)
    del X
    preds = []
    for s in (0, 1):
        p = reg.predict(design(test_idx, g, s, use))
        p[~np.isfinite(D["r_scan"][test_idx, g, s])] = -np.inf
        preds.append(p)
    return preds


JOBS: Path | None = None


def run_month(job):
    """Один месяц одной геометрии; результат сохраняется на диск (повторный запуск пропускает готовые)."""
    g, mo = job
    ck = JOBS / f"{g}_{mo}.npz"
    if ck.exists():
        z = np.load(ck)
        out = {m: dict(idx=z[m + "_idx"], side=z[m + "_side"], pred=z[m + "_pred"]) for m in ("full", "small25")}
        return g, mo, out, list(z["cols"]), int(z["ntr"]), 0.0
    gi = GN.index(g)
    ms = pd.Timestamp(mo + "-01", tz="UTC").timestamp()
    test_idx = np.flatnonzero(D["month"] == mo)
    rows = train_rows(gi, ms)
    t0 = time.time()
    out = {}
    cols_small = select_features(rows, gi)
    for name, cols in (("full", None), ("small25", cols_small)):
        pl, ps = fit_predict(rows, gi, test_idx, cols)
        best = np.maximum(pl, ps)
        side = np.where(pl >= ps, 0, 1)
        out[name] = dict(idx=test_idx, side=side, pred=best)
    names = [D["names"][j] for j in cols_small]
    ntr = len(rows[0]) + len(rows[1])
    np.savez(ck.with_suffix(".tmp.npz"), cols=np.array(names), ntr=ntr,
             **{f"{m}_{k}": v for m, o in out.items() for k, v in o.items()})
    ck.with_suffix(".tmp.npz").replace(ck)
    return g, mo, out, names, ntr, time.time() - t0


# ---------------------------------------------------------------- отчёт
def tstat(v: pd.Series) -> float:
    return float(v.mean() / v.std() * np.sqrt(len(v))) if len(v) > 2 and v.std() > 0 else 0.0


def summary(tr: pd.DataFrame, col: str = "r_proj") -> dict:
    if len(tr) < 5:
        return dict(n=int(len(tr)))
    r = tr[col]
    pct = r * tr.risk_frac * 100
    day = r.groupby(tr.t // 86400).sum()
    week = r.groupby(tr.t // (7 * 86400)).sum()
    by_sym = r.groupby(tr.sym).sum().sort_values(ascending=False)
    srt = r.sort_values(ascending=False)
    top1 = srt.iloc[:max(1, len(srt) // 100)].sum()
    yr = tr.assign(r=r, pct=pct).groupby(tr.month.str[:4]).agg(n=("r", "size"), mean_r=("r", "mean"), pct=("pct", "mean"))
    mon = tr.assign(r=r).groupby("month").r.mean()
    return dict(
        n=int(len(tr)), mean_r=round(float(r.mean()), 4), mean_r_scanner_cost=round(float(tr.r_scan.mean()), 4),
        mean_pct=round(float(pct.mean()), 4), median_pct=round(float(pct.median()), 4), win=round(float((r > 0).mean()), 3),
        t_daily=round(tstat(day), 2), t_weekly=round(tstat(week), 2),
        by_year={k: dict(n=int(v.n), mean_r=round(v.mean_r, 4), pct=round(v.pct, 4)) for k, v in yr.iterrows()},
        months_positive=f"{int((mon > 0).sum())}/{len(mon)}",
        by_month={k: round(float(v), 4) for k, v in mon.items()},
        mean_r_without_top3_coins=round(float(r[~tr.sym.isin(by_sym.index[:3])].mean()), 4),
        top3_coins=list(by_sym.index[:3]),
        share_profit_top1pct_trades=round(float(top1 / r.sum()), 2) if r.sum() > 0 else None,
        sum_r=round(float(r.sum()), 1), sum_r_top1pct=round(float(top1), 1),
        mean_r_without_top1pct=round(float(srt.iloc[max(1, len(srt) // 100):].mean()), 4),
    )


def trades_frame(idx, side, g_name) -> pd.DataFrame:
    gi = GN.index(g_name)
    return pd.DataFrame(dict(t=D["t"][idx], sym=D["sym"][idx], month=D["month"][idx], side=side,
                             r_scan=D["r_scan"][idx, gi, side], r_proj=D["r_proj"][idx, gi, side],
                             risk_frac=D["risk_frac"][idx, gi, side]))


def with_filters(tr: pd.DataFrame) -> dict:
    res = dict(all=summary(tr))
    for ms in MIN_STOPS:
        res[f"min_stop_{ms * 100:.1f}pct"] = summary(tr[tr.risk_frac >= ms])
    res["long_only"] = summary(tr[tr.side == 0])
    res["short_only"] = summary(tr[tr.side == 1])
    return res


def stage_wf(root: Path, out: Path) -> None:
    global D, JOBS
    JOBS = root / "wf_jobs"
    JOBS.mkdir(exist_ok=True)
    D = load(root)
    months = sorted(set(D["month"]))
    test_months = months[3:]
    res = dict(rows=int(len(D["t"])), coins=int(len(set(D["sym"]))), months=f"{months[0]}..{months[-1]}",
               test_months=f"{test_months[0]}..{test_months[-1]}", geometries={})
    print("строк", res["rows"], "монет", res["coins"], flush=True)
    # (a) безусловно: все точки, обе стороны
    for g in GN:
        gi = GN.index(g)
        parts = []
        for s in (0, 1):
            idx = np.flatnonzero(np.isfinite(D["r_scan"][:, gi, s]))
            parts.append(trades_frame(idx, np.full(len(idx), s), g))
        tr = pd.concat(parts)
        tr_test = tr[tr.month >= test_months[0]]
        res["geometries"][g] = dict(unconditional_all_months=with_filters(tr),
                                    unconditional_test_months=summary(tr_test),
                                    exit_reasons={str(k): round(float(v), 3) for k, v in
                                                  pd.Series(D["reason"][:, gi, :].ravel()).value_counts(normalize=True).items() if k >= 0})
        print(g, "безусловно", res["geometries"][g]["unconditional_all_months"]["all"]["mean_r"], flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    # (b)/(c) walk-forward
    jobs = [(g, mo) for g in MODEL_G for mo in test_months]
    store = {}
    feats = {}
    with Pool(3, maxtasksperchild=1) as pool:
        for g, mo, o, cols, ntr, sec in pool.imap_unordered(run_month, jobs):
            store[(g, mo)] = o
            feats[f"{g}|{mo}"] = cols
            print(g, mo, "обучение", ntr, f"{sec:.0f} с", flush=True)
    all_trades = []
    for g in MODEL_G:
        for meth in ("full", "small25"):
            sel = {"pred_gt_0": [], "top10pct": []}
            for mo in test_months:
                o = store[(g, mo)][meth]
                fin = np.isfinite(o["pred"])
                k0 = fin & (o["pred"] > 0)
                sel["pred_gt_0"].append((o["idx"][k0], o["side"][k0], o["pred"][k0]))
                q = np.quantile(o["pred"][fin], 0.9) if fin.sum() > 10 else np.inf
                k1 = fin & (o["pred"] >= q)
                sel["top10pct"].append((o["idx"][k1], o["side"][k1], o["pred"][k1]))
            for rule, lst in sel.items():
                idx = np.concatenate([a for a, _, _ in lst])
                side = np.concatenate([b for _, b, _ in lst])
                pred = np.concatenate([c for _, _, c in lst])
                tr = trades_frame(idx, side, g)
                fx = trades_frame(idx, side, g + "_fix")
                key = f"{meth}_{rule}"
                res["geometries"][g][key] = with_filters(tr)
                # тот же вход, выход без трейлинга (чистый стоп + цель/время)
                res["geometries"][g][key]["same_entries_fixed_exit"] = summary(fx.dropna(subset=["r_proj"]))
                # сортирует ли прогноз исходы: квинтили прогноза
                qn = pd.qcut(pred, 5, labels=False, duplicates="drop") if len(pred) > 50 else np.zeros(len(pred))
                res["geometries"][g][key]["by_pred_quintile_mean_r"] = {
                    int(k): round(float(v), 4) for k, v in tr.r_proj.groupby(np.asarray(qn)).mean().items()}
                tr = tr.assign(geom=g, method=key, pred=pred)
                all_trades.append(tr)
        # выход без трейлинга, безусловно (для сравнения)
        print(g, json.dumps({k: res["geometries"][g][k]["all"].get("mean_r") for k in res["geometries"][g]
                             if k.startswith(("full", "small"))}), flush=True)
    res["small25_features_last_month"] = {g: feats[f"{g}|{test_months[-1]}"] for g in MODEL_G}
    res["small25_feature_stability"] = {g: pd.Series([c for mo in test_months for c in feats[f"{g}|{mo}"]]).value_counts().head(15).to_dict()
                                        for g in MODEL_G}
    pd.concat(all_trades).to_csv(out.with_suffix(".trades.csv.gz"), index=False, float_format="%.6g")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("готово", flush=True)
