"""Помесячная проверка вне выборки: дают ли открытый интерес и лонги/шорты плюс к свечам (19.10.2026).

Вход: <feat_dir> от oi_features.py и universe.csv (month,sym: топ-40 по обороту прошлых 30 дней, без TradFi/стейблов).
Модели как у сканера (HistGradientBoostingRegressor) на чистый R лонга и шорта. Сделка, если прогноз лучшей стороны > порога.
Набор A: только свечи. Набор B: свечи + metrics. Переобучение раз в квартал на всех прошлых данных (отступ 6 ч), кварталы считаются параллельно.
Запуск: python oi_walkforward.py <feat_dir> <universe.csv> <out.json>
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CANDLE = ["ret_1h", "ret_4h", "ret_24h", "atr_frac", "vol_ratio", "taker_buy_1h", "range_pos_24h"]
METRICS = ["oi_chg_1h", "oi_minus_px_1h", "oi_chg_4h", "oi_minus_px_4h", "oi_chg_24h", "oi_minus_px_24h", "oi_z_7d",
           "top_acc_lvl", "top_acc_chg_4h", "top_acc_z_7d", "top_pos_lvl", "top_pos_chg_4h", "top_pos_z_7d",
           "crowd_lvl", "crowd_chg_4h", "crowd_z_7d", "taker_ls_1h", "oi_value_usd", "oi_to_vol"]
SETS = {"A_svechi": CANDLE, "B_svechi_plus_oi": CANDLE + METRICS}
THRESHOLDS = [0.0, 0.1, 0.2]


def load(feat: Path, uni: pd.DataFrame) -> pd.DataFrame:
    keep = uni.groupby("sym").month.apply(set).to_dict()
    parts = []
    for sym, months in keep.items():
        p = feat / f"{sym}.csv.gz"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["month"] = pd.to_datetime(d.t, unit="ms", utc=True).dt.strftime("%Y-%m")
        parts.append(d[d.month.isin(months)])
    d = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["r_long", "r_short", "cost_r_side"])
    d["net_long"] = d.r_long - 2 * d.cost_r_side
    d["net_short"] = d.r_short - 2 * d.cost_r_side
    return d.sort_values("t").reset_index(drop=True)


def model():
    return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, min_samples_leaf=200, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0)


def summary(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return dict(trades=0)
    day = tr.groupby(pd.to_datetime(tr.t, unit="ms", utc=True).dt.date).net.sum()
    t = float(day.mean() / day.std() * np.sqrt(len(day))) if len(day) > 2 and day.std() > 0 else 0.0
    by_sym = tr.groupby("sym").net.sum().sort_values(ascending=False)
    year = tr.groupby(tr.month.str[:4]).agg(trades=("net", "size"), mean_r=("net", "mean"), pct=("pct", "mean"))
    return dict(trades=int(len(tr)), mean_r=round(float(tr.net.mean()), 4), win=round(float((tr.net > 0).mean()), 3),
                mean_pct_price=round(float(tr.pct.mean()), 4), t_daily=round(t, 2),
                mean_r_without_top3_coins=round(float(tr[~tr.sym.isin(by_sym.index[:3])].net.mean()), 4),
                share_from_top3_coins=round(float(by_sym.iloc[:3].sum() / tr.net.sum()), 2) if tr.net.sum() > 0 else None,
                by_year={k: dict(trades=int(v.trades), mean_r=round(v.mean_r, 4), pct=round(v.pct, 4)) for k, v in year.iterrows()},
                pct_median=round(float(tr.pct.median()), 4),
                pct_without_top10_trades=round(float(tr.pct.sort_values().iloc[:-10].mean()), 4) if len(tr) > 20 else None,
                months_positive=f"{int((tr.groupby('month').net.sum() > 0).sum())}/{tr.month.nunique()}")


D = None


def run_block(first: str) -> dict:
    """Квартал с месяца first: обучение на всём до него (отступ 6 ч), прогноз на 3 месяца вне выборки."""
    d = D
    y, mo = int(first[:4]), int(first[5:])
    test = d[d.month.isin([f"{y}-{mo + i:02d}" for i in range(3)])]
    train = d[d.t < test.t.min() - 6 * 3_600_000]
    out = {}
    for name, cols in SETS.items():
        pl = model().fit(train[cols], train.net_long).predict(test[cols])
        ps = model().fit(train[cols], train.net_short).predict(test[cols])
        best = np.maximum(pl, ps)
        net = np.where(pl >= ps, test.net_long, test.net_short)
        for th in THRESHOLDS:
            k = best > th
            tr = test.loc[k, ["t", "sym", "month", "risk_frac"]].copy()
            tr["net"] = net[k]
            tr["side"] = np.where(pl >= ps, "long", "short")[k]
            tr["pct"] = tr.net * tr.risk_frac * 100
            out[(name, th)] = tr
    print(first, len(train), len(test), flush=True)
    return out


def main() -> None:
    global D
    feat, uni_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    d = D = load(feat, pd.read_csv(uni_path))
    months = sorted(d.month.unique())
    test_months = [m for m in months if m >= "2024-01"]
    res = dict(rows=int(len(d)), coins=int(d.sym.nunique()), months=f"{months[0]}..{months[-1]}",
               base_mean_net_long=round(float(d.net_long.mean()), 4), base_mean_net_short=round(float(d.net_short.mean()), 4))
    blocks = sorted({f"{m[:4]}-{(int(m[5:]) - 1) // 3 * 3 + 1:02d}" for m in test_months})
    trades = {(s, th): [] for s in SETS for th in THRESHOLDS}
    with Pool(4) as pool:  # fork: процессы видят D без копирования
        for part in pool.imap(run_block, blocks):
            for k, v in part.items():
                trades[k].append(v)
    allt = []
    for (s_, th), parts in trades.items():
        x = pd.concat(parts)
        x["set"], x["porog"] = s_, th
        allt.append(x)
    pd.concat(allt).to_csv(out.with_suffix(".trades.csv.gz"), index=False, float_format="%.6g")
    res["results"] = {f"{s}_porog_{th}": summary(pd.concat(trades[(s, th)])) for s, th in trades}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
