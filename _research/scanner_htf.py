"""Старшие таймфреймы (4 ч и 1 д) для ИИ входа сканера: дают ли они преимущество? (22.10.2026)

Основа — данные и walk-forward из scanner_ai_history.py / scanner_ai_wf.py (222 монеты 2025-01…2026-09 без ошибки
выжившего, переобучение каждый месяц, тест 2025-04…2026-09, издержки проекта 0.07/0.12 % за сторону + funding).
К 243 признакам сканера добавлены признаки 4h и 1d, посчитанные только по закрытым барам на момент решения t
(t — закрытие 5m свечи), плюс сила монеты относительно BTC за 7 и 30 дней (как в ротации).
Сравнение на тех же точках и месяцах: база (243, прогнозы из wf_jobs) против база+старшие ТФ и только старшие ТФ.

  python scanner_htf.py features <root>
  python scanner_htf.py wf <root> <out.json>
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import scanner_ai_wf as W
from scanner_ai_history import GN

GEOMS = ["G0_2atr5m_2R_6h", "G4b_1.5atr1h_2R_24h"]


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def tf_features(m: pd.DataFrame, rule: str, prefix: str, rets: tuple) -> pd.DataFrame:
    """Признаки по закрытым барам; индекс — время закрытия бара."""
    b = m.resample(rule, label="left", closed="left").agg(dict(o="first", h="max", l="min", c="last", v="sum")).dropna()
    width = pd.Timedelta(rule)
    b.index = b.index + width  # время закрытия
    c = b.c
    tr = pd.concat([b.h - b.l, (b.h - c.shift()).abs(), (b.l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    n = np.arange(1, len(b) + 1)
    f = pd.DataFrame(index=b.index)
    for k in rets:
        f[f"{prefix}_ret{k}"] = np.log(c / c.shift(k))
    f[f"{prefix}_atr_frac"] = (atr / c).where(n >= 14)
    for span in (20, 50):
        f[f"{prefix}_ema{span}_dist_atr"] = ((c - c.ewm(span=span, adjust=False).mean()) / atr).where(n >= span)
    f[f"{prefix}_rsi14"] = rsi(c).where(n >= 15)
    hi, lo = b.h.rolling(20).max(), b.l.rolling(20).min()
    f[f"{prefix}_range20_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    lv = np.log(b.v.replace(0, np.nan))
    f[f"{prefix}_vol_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    return f


def coin(root: Path, sym: str, btc: pd.DataFrame | None) -> tuple[np.ndarray, list[str]]:
    z = np.load(root / "feat" / f"{sym}.npz")
    t = z["t"]
    parts = [np.load(p) for p in sorted((root / "m1" / sym).glob("*.npy"))]
    a = np.concatenate(parts)
    a = a[np.argsort(a[:, 0], kind="stable")]
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
    m = pd.DataFrame(dict(o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], v=a[:, 5]),
                     index=pd.to_datetime(a[:, 0] + 0, unit="s", utc=True))
    f4 = tf_features(m, "4h", "h4", (1, 3, 6))
    fd = tf_features(m, "1D", "d1", (1, 3, 7, 30))
    tt = pd.to_datetime(t, unit="s", utc=True)
    # последний закрытый бар на момент t (закрытие бара <= t)
    x4 = f4.reindex(f4.index.union(tt)).ffill().reindex(tt)
    xd = fd.reindex(fd.index.union(tt)).ffill().reindex(tt)
    # бар старше двух периодов (разрыв в данных) не используется
    age4 = pd.Series(f4.index, index=f4.index).reindex(f4.index.union(tt)).ffill().reindex(tt)
    aged = pd.Series(fd.index, index=fd.index).reindex(fd.index.union(tt)).ffill().reindex(tt)
    x4[(tt - pd.DatetimeIndex(age4)).to_numpy() > np.timedelta64(8, "h")] = np.nan
    xd[(tt - pd.DatetimeIndex(aged)).to_numpy() > np.timedelta64(2, "D")] = np.nan
    # движение с начала текущего дня (UTC) по последней закрытой минуте
    close_min = pd.Series(m.c.to_numpy(), index=m.index + pd.Timedelta(minutes=1))
    px = close_min.reindex(close_min.index.union(tt)).ffill().reindex(tt)
    day_open = m.o.resample("1D").first()
    dop = day_open.reindex(tt.floor("D")).to_numpy()
    out = pd.concat([x4.reset_index(drop=True), xd.reset_index(drop=True)], axis=1)
    out["d1_today_ret"] = np.log(px.to_numpy() / dop)
    if btc is not None:
        for k in (7, 30):
            b = btc[f"d1_ret{k}"].reindex(btc.index.union(tt)).ffill().reindex(tt).to_numpy()
            out[f"d1_rs{k}_vs_btc"] = out[f"d1_ret{k}"].to_numpy() - b
    else:
        out["d1_rs7_vs_btc"] = 0.0
        out["d1_rs30_vs_btc"] = 0.0
    return out.to_numpy(np.float32), list(out.columns)


def job(args):
    root, sym = args
    out = root / "htf" / f"{sym}.npz"
    if out.exists():
        return sym + " skip"
    z = np.load(root / "feat" / f"{sym}.npz")
    if "empty" in z.files:
        np.savez(out, empty=np.array([1]))
        return sym + " empty"
    btc = None
    if sym != "BTCUSDT":
        a = np.concatenate([np.load(p) for p in sorted((root / "m1" / "BTCUSDT").glob("*.npy"))])
        a = a[np.argsort(a[:, 0], kind="stable")]
        a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
        m = pd.DataFrame(dict(o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], v=a[:, 5]),
                         index=pd.to_datetime(a[:, 0], unit="s", utc=True))
        btc = tf_features(m, "1D", "d1", (1, 3, 7, 30))
    x, names = coin(root, sym, btc)
    np.savez_compressed(out.with_suffix(".tmp.npz"), x=x, names=np.array(names))
    out.with_suffix(".tmp.npz").replace(out)
    return f"{sym} {x.shape}"


def stage_features(root: Path) -> None:
    (root / "htf").mkdir(exist_ok=True)
    syms = [p.stem for p in sorted((root / "feat").glob("*.npz"))]
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, [(root, s) for s in syms]):
            print(r, flush=True)


# ---------------------------------------------------------------- walk-forward
def load(root: Path) -> dict:
    parts, names, hnames = [], None, None
    for p in sorted((root / "feat").glob("*.npz")):
        z = np.load(p)
        if "empty" in z.files:
            continue
        h = np.load(root / "htf" / p.name)
        names, hnames = list(z["names"]), list(h["names"])
        tu = np.load(root / "feat_turn" / f"{p.stem}.npy")
        ok = (tu[:, 0] >= 1e7) & (tu[:, 1] >= 30)
        part = {k: z[k][ok] for k in z.files if k != "names"}
        part["x"] = np.concatenate([part["x"].astype(np.float32), h["x"][ok]], axis=1)
        parts.append(dict(sym=np.full(ok.sum(), p.stem), **part))
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    o = np.argsort(d["t"], kind="stable")
    d = {k: v[o] for k, v in d.items()}
    del parts
    d["names"] = names + hnames
    d["n_base"] = len(names)
    d["month"] = pd.to_datetime(d["t"], unit="s", utc=True).strftime("%Y-%m").to_numpy()
    c = np.where(np.isin(d["sym"], list(W.MAJORS)), W.PROJ_MAJOR, W.PROJ_OTHER).astype(np.float32)
    d["r_proj"] = d["gross_r"] - c[:, None, None] * d["cost_unit"] + d["fund_r"]
    return d


JOBS: Path | None = None


def run_month(args):
    g, mo = args
    ck = JOBS / f"{g}_{mo}.npz"
    if ck.exists():
        z = np.load(ck)
        return g, mo, {m: dict(idx=z[m + "_idx"], side=z[m + "_side"], pred=z[m + "_pred"]) for m in ("htf", "htf_only")}, 0.0
    gi = GN.index(g)
    ms = pd.Timestamp(mo + "-01", tz="UTC").timestamp()
    test_idx = np.flatnonzero(W.D["month"] == mo)
    rows = W.train_rows(gi, ms)
    t0 = time.time()
    out = {}
    nb = W.D["n_base"]
    for name, cols in (("htf", None), ("htf_only", list(range(nb, W.D["x"].shape[1])))):
        pl, ps = W.fit_predict(rows, gi, test_idx, cols)
        out[name] = dict(idx=test_idx, side=np.where(pl >= ps, 0, 1), pred=np.maximum(pl, ps))
    np.savez(ck.with_suffix(".tmp.npz"), **{f"{m}_{k}": v for m, o in out.items() for k, v in o.items()})
    ck.with_suffix(".tmp.npz").replace(ck)
    return g, mo, out, time.time() - t0


def stage_wf(root: Path, out: Path) -> None:
    global JOBS
    JOBS = root / "htf_jobs"
    JOBS.mkdir(exist_ok=True)
    W.D = load(root)
    months = sorted(set(W.D["month"]))
    test_months = months[3:]
    print("строк", len(W.D["t"]), "признаков", W.D["x"].shape[1], flush=True)
    store = {}
    with Pool(3, maxtasksperchild=1) as pool:
        for g, mo, o, sec in pool.imap_unordered(run_month, [(g, mo) for g in GEOMS for mo in test_months]):
            store[(g, mo)] = o
            print(g, mo, f"{sec:.0f} с", flush=True)
    res = dict(rows=int(len(W.D["t"])), htf_features=W.D["names"][W.D["n_base"]:], test_months=f"{test_months[0]}..{test_months[-1]}",
               geometries={})
    for g in GEOMS:
        res["geometries"][g] = {}
        for meth in ("base", "htf", "htf_only"):
            lst = []
            for mo in test_months:
                if meth == "base":
                    z = np.load(root / "wf_jobs" / f"{g}_{mo}.npz")
                    o = dict(idx=z["full_idx"], side=z["full_side"], pred=z["full_pred"])
                    assert np.array_equal(o["idx"], store[(g, mo)]["htf"]["idx"]), "row order differs from base run"
                else:
                    o = store[(g, mo)][meth]
                k = np.isfinite(o["pred"]) & (o["pred"] > 0)
                lst.append((o["idx"][k], o["side"][k], o["pred"][k]))
            idx = np.concatenate([a for a, _, _ in lst])
            side = np.concatenate([b for _, b, _ in lst])
            pred = np.concatenate([c for _, _, c in lst])
            tr = W.trades_frame(idx, side, g)
            s = W.summary(tr)
            qn = pd.qcut(pred, 5, labels=False, duplicates="drop") if len(pred) > 50 else np.zeros(len(pred))
            s["by_pred_quintile_mean_r"] = {int(k): round(float(v), 4) for k, v in tr.r_proj.groupby(np.asarray(qn)).mean().items()}
            s["long_only"] = {k: v for k, v in W.summary(tr[tr.side == 0]).items() if k in ("n", "mean_r", "mean_pct", "t_daily")}
            s["short_only"] = {k: v for k, v in W.summary(tr[tr.side == 1]).items() if k in ("n", "mean_r", "mean_pct", "t_daily")}
            res["geometries"][g][meth] = s
            print(g, meth, s.get("n"), s.get("mean_r"), s.get("mean_pct"), s.get("t_daily"), s.get("months_positive"), flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("готово", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "features":
        stage_features(Path(sys.argv[2]))
    else:
        stage_wf(Path(sys.argv[2]), Path(sys.argv[3]))
