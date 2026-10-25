"""Walk-forward для scalp_1m.py: ИИ (LightGBM) предсказывает ожидаемый результат лимитки (неисполненная = 0)
по состоянию рынка и параметрам кандидата; в каждой точке берётся лучший кандидат, если прогноз выше порога.
Обучение — на всех прошлых месяцах (не меньше 3), проверка — следующий месяц. Плюс честный отбор простого правила
(лучшее сочетание уровень × выход × сторона на прошлых месяцах) для сравнения.

  python scalp_1m_wf.py <out_dir> <report.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from scalp_1m import GRID, LEVELS, EXITS  # noqa: E402

CAND = [f"g{g}" for g in GRID] + LEVELS
DIRECTIONAL = ("r1_", "r5_", "r15_", "r60_", "r240_", "d_", "tb", "btc")
MODE = sys.argv[3] if len(sys.argv) > 3 else "1m"   # "flow" — секундные данные, период = день
MIN_TRAIN = 3
if MODE == "flow":
    import scalp_flow as SF
    CAND, EXITS, DIRECTIONAL, MIN_TRAIN = SF.CAND, SF.EXITS, SF.DIRECTIONAL, 4


class Data:
    """Метки (строка = кандидат) отдельно от признаков точки (монета × время), чтобы влезть в память."""

    def __init__(self, out: Path):
        base, lab, T, S = [], [], [], []
        off = 0
        for f in sorted(out.glob("*.npz")):
            z = np.load(f, allow_pickle=True)
            if "empty" in z.files:
                continue
            self.cols = list(z["base_cols"])
            base.append(z["base"])
            T.append(z["t"])
            S += [f.stem] * len(z["t"])
            lab.append(pd.DataFrame({"pt": z["pt"].astype(np.int64) + off, "side": z["side"], "cand": z["cand"],
                                     "exit": z["exit"], "off": z["off"], "net": z["net"],
                                     "gross": z["gross"] if "gross" in z.files else np.full(len(z["pt"]), np.nan, np.float32)}))
            off += len(z["t"])
        self.base = np.concatenate(base)
        self.pt_t = np.concatenate(T)
        self.pt_sym = np.array(S)
        self.lab = pd.concat(lab, ignore_index=True)
        self.mirror = np.array([c.startswith(DIRECTIONAL) for c in self.cols])
        lab = self.lab
        lab["t"] = self.pt_t[lab.pt.to_numpy()]
        dt = pd.to_datetime(self.pt_t, unit="s")
        self.pt_month = ((dt.year * 100 + dt.month).to_numpy() if MODE == "1m" else self.pt_t // 86400).astype(np.int32)
        self.syms, self.pt_symi = np.unique(self.pt_sym, return_inverse=True)
        lab["month"] = self.pt_month[lab.pt.to_numpy()]
        lab["day"] = (lab.t // 86400).astype(np.int32)
        lab["sym"] = self.pt_symi[lab.pt.to_numpy()].astype(np.int16)
        lab.drop(columns="t", inplace=True)
        lab["filled"] = np.isfinite(lab.net)
        lab["ev"] = lab.net.fillna(0.0).clip(-0.03, 0.03).astype(np.float32)
        self.feats = self.cols + ["side", "cand", "exit", "off"]

    def X(self, rows: pd.DataFrame) -> pd.DataFrame:
        b = self.base[rows.pt.to_numpy()].copy()
        sd = rows.side.to_numpy().astype(np.float32)
        b[:, self.mirror] *= sd[:, None]
        x = pd.DataFrame(b, columns=self.cols, index=rows.index)
        for c in ("side", "cand", "exit", "off"):
            x[c] = rows[c].to_numpy()
        return x


def stats(net: np.ndarray, day: np.ndarray) -> dict:
    if len(net) == 0:
        return {"n": 0}
    s = pd.Series(net).groupby(day).sum()
    t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 and s.std() > 0 else np.nan
    return {"n": int(len(net)), "mean_pct": round(float(np.mean(net) * 100), 4), "sum_pct": round(float(np.sum(net) * 100), 1),
            "win": round(float(np.mean(net > 0)), 3), "t_days": round(float(t), 2)}


def clean(o):
    """numpy-ключи и значения -> обычные для json."""
    if isinstance(o, dict):
        return {(k.item() if hasattr(k, "item") else k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o.item() if hasattr(o, "item") else o


def main() -> None:
    out, rep = Path(sys.argv[1]), Path(sys.argv[2])
    D = Data(out)
    df, feats = D.lab, D.feats
    print("строк", len(df), "точек", len(D.pt_t), flush=True)
    months = sorted(df.month.unique())
    res = {"all_rows_fill": float(df.filled.mean()),
           "unconditional": {}, "ai": {}, "rule": [], "months": months}
    # безусловно: каждое правило на всех месяцах
    g = df[df.filled].groupby(["cand", "exit", "side"]).net
    u = g.agg(["mean", "count"]).reset_index()
    u["cand"] = u.cand.map(lambda i: CAND[i])
    u["exit"] = u.exit.map(lambda i: f"tp{EXITS[i][0]}_sl{EXITS[i][1]}")
    u["mean_pct"] = u["mean"] * 100
    res["unconditional"] = u.drop(columns="mean").round(4).to_dict("records")
    print(u.sort_values("mean_pct").tail(8).to_string(), flush=True)
    thr_q = [0.0, 0.0005, 0.001, 0.002]
    picks = {q: [] for q in thr_q}
    top = {k: [] for k in ("top1pct", "top0.1pct")}
    for mi, m in enumerate(months):
        if mi < MIN_TRAIN:
            continue
        mon = df.month.to_numpy()
        tri = np.flatnonzero(mon < m)
        rng = np.random.default_rng(mi)
        trs = df.iloc[np.sort(rng.choice(tri, min(len(tri), 4_000_000), replace=False))]
        te = df[mon == m]
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=500,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        model.fit(D.X(trs), trs.ev, categorical_feature=["cand", "exit"])
        p = model.predict(D.X(te))
        te = te.assign(pred=p)
        best = te.loc[te.groupby("pt").pred.idxmax()]
        for q in thr_q:
            sel = best[(best.pred > q) & best.filled]
            picks[q].append(sel[["net", "gross", "day", "sym", "month", "cand", "exit", "side", "pred"]].assign(placed=(best.pred > q).sum()))
        for k, frac in (("top1pct", 0.01), ("top0.1pct", 0.001)):
            cut = np.quantile(best.pred, 1 - frac)
            sel = best[(best.pred >= cut) & best.filled]
            top[k].append(sel[["net", "day", "sym", "month", "pred"]])
        # честное простое правило: лучшее на прошлом
        trf = df.iloc[tri]
        gt = trf[trf.filled].groupby(["cand", "exit", "side"]).net.mean()
        del trf
        bc = gt.idxmax()
        sel = te[(te.cand == bc[0]) & (te.exit == bc[1]) & (te.side == bc[2]) & te.filled]
        res["rule"].append({"month": m, "rule": f"{CAND[bc[0]]} tp{EXITS[bc[1]][0]}_sl{EXITS[bc[1]][1]} side{bc[2]}",
                            "train_mean_pct": round(gt.max() * 100, 4), **stats(sel.net.to_numpy(), sel.day.to_numpy())})
        print(m, "rule", res["rule"][-1], flush=True)
        q0 = picks[0.0][-1]
        print(m, "ai>0", stats(q0.net.to_numpy(), q0.day.to_numpy()), "corr", round(float(np.corrcoef(te.pred, te.ev)[0, 1]), 4), flush=True)
        imp = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
        res.setdefault("importance", {})[m] = imp.head(12).round(0).to_dict()
    for q, lst in picks.items():
        a = pd.concat(lst)
        half = a.month < sorted(a.month.unique())[len(a.month.unique()) // 2]
        noTop = a[~a.sym.isin(a.groupby("sym").net.sum().nlargest(3).index)]
        res["ai"][f"pred>{q*100:.2f}%"] = {"all": stats(a.net.to_numpy(), a.day.to_numpy()),
                                           "gross_mean_pct": round(float(a.gross.mean() * 100), 4),
                                           "placed": int(a.placed.groupby(a.month).first().sum()) if len(a) else 0,
                                           "h1": stats(a[half].net.to_numpy(), a[half].day.to_numpy()),
                                           "h2": stats(a[~half].net.to_numpy(), a[~half].day.to_numpy()),
                                           "no_top3_coins": stats(noTop.net.to_numpy(), noTop.day.to_numpy()),
                                           "months_pos": int((a.groupby("month").net.sum() > 0).sum()),
                                           "months": int(a.month.nunique()),
                                           "by_month_pct": (a.groupby("month").net.mean() * 100).round(4).to_dict()}
    for k, lst in top.items():
        a = pd.concat(lst)
        res["ai"][k] = {"all": stats(a.net.to_numpy(), a.day.to_numpy()),
                        "months_pos": int((a.groupby("month").net.sum() > 0).sum()),
                        "by_month_pct": (a.groupby("month").net.mean() * 100).round(4).to_dict()}
    for q, lst in picks.items():
        pd.concat(lst).to_csv(rep.with_name(rep.stem + f"_picks_{q}.csv.gz"), index=False)
    rep.write_text(json.dumps(clean(res), ensure_ascii=False, indent=1, default=str))
    print(json.dumps(clean(res["ai"]), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
