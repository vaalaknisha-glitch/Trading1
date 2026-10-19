"""Признаки (свечи + открытый интерес/лонги-шорты) и исход сделки как у сканера, по одной монете.

Точки решения каждые 30 мин. Вход по открытию следующей 5m свечи, стоп 2 ATR(14, 5m), цель 2R (4 ATR),
удержание до 6 ч, при неоднозначной свече сначала стоп. Исход в R до издержек (r_long/r_short) и цена одной стороны в R (cost_r_side при 0.07 %/0.12 %).
Metrics берутся с задержкой ещё на одну свечу (снимок Binance может публиковаться с опозданием).
Запуск: python oi_features.py <in_dir> <out_dir> [SYM ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BIG = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"}
HOLD, STOP, RR = 72, 2.0, 2.0


def outcome(o, h, l, c, atr, i, side, cost):
    entry = o[i + 1]
    risk = STOP * atr[i]
    if not np.isfinite(risk) or risk <= 0:
        return np.nan
    stop, target = entry - side * risk, entry + side * RR * risk
    end = min(i + 1 + HOLD, len(o))
    for j in range(i + 1, end):
        hit_s = l[j] <= stop if side == 1 else h[j] >= stop
        if hit_s:
            fill = min(o[j], stop) if side == 1 else max(o[j], stop)
            break
        hit_t = h[j] >= target if side == 1 else l[j] <= target
        if hit_t:
            fill = target
            break
    else:
        if end - (i + 1) < HOLD:
            return np.nan
        fill = c[end - 1]
    return side * (fill - entry) / risk  # до издержек; издержки в R: cost_r_side * 2


def build(path: Path) -> pd.DataFrame:
    sym = path.name.split(".")[0]
    d = pd.read_csv(path)
    d = d.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    # Только непрерывные куски по 5 мин: разрывы в архиве не склеиваем.
    t = d.open_time.to_numpy()
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    qv, tb = d.quote_volume.to_numpy(float), d.taker_buy_quote_volume.to_numpy(float)
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - prev), abs(l - prev)))
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    cs = pd.Series(c)
    f = pd.DataFrame({"t": t, "sym": sym})
    for n, k in (("1h", 12), ("4h", 48), ("24h", 288)):
        f[f"ret_{n}"] = np.log(cs / cs.shift(k))
    f["atr_frac"] = atr / c
    f["vol_ratio"] = pd.Series(qv).rolling(12).sum() / pd.Series(qv).rolling(288).sum() * 24
    f["taker_buy_1h"] = pd.Series(tb).rolling(12).sum() / pd.Series(qv).rolling(12).sum()
    f["range_pos_24h"] = (cs - pd.Series(l).rolling(288).min()) / (pd.Series(h).rolling(288).max() - pd.Series(l).rolling(288).min())
    # Metrics: сдвиг на 1 свечу (запас на опоздание публикации), пропуски до 2 свечей заполняем.
    m = d[["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
           "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]].shift(1).ffill(limit=2)
    oi = np.log(m.sum_open_interest.where(m.sum_open_interest > 0))
    for n, k in (("1h", 12), ("4h", 48), ("24h", 288)):
        f[f"oi_chg_{n}"] = oi - oi.shift(k)
        f[f"oi_minus_px_{n}"] = f[f"oi_chg_{n}"] - f[f"ret_{n}"]
    f["oi_z_7d"] = (oi - oi.rolling(2016).mean()) / oi.rolling(2016).std()
    for name, col in (("top_acc", "count_toptrader_long_short_ratio"), ("top_pos", "sum_toptrader_long_short_ratio"),
                      ("crowd", "count_long_short_ratio")):
        x = np.log(m[col].where(m[col] > 0))
        f[f"{name}_lvl"] = x
        f[f"{name}_chg_4h"] = x - x.shift(48)
        f[f"{name}_z_7d"] = (x - x.rolling(2016).mean()) / x.rolling(2016).std()
    tk = np.log(m.sum_taker_long_short_vol_ratio.where(m.sum_taker_long_short_vol_ratio > 0))
    f["taker_ls_1h"] = tk.rolling(12).mean()
    f["oi_value_usd"] = np.log(m.sum_open_interest_value)
    f["oi_to_vol"] = np.log(m.sum_open_interest_value / pd.Series(qv).rolling(288).sum())
    # Точки решения: каждые 30 мин, только если 288 предыдущих свечей и 73 следующих идут без разрывов.
    gap = np.r_[0, np.diff(t) != 300_000].cumsum()
    seg_pos = pd.Series(np.arange(len(t))).groupby(gap).cumcount().to_numpy()
    seg_len = pd.Series(gap).map(pd.Series(gap).value_counts()).to_numpy()
    seg_left = seg_len - seg_pos - 1
    close_t = t + 300_000
    idx = np.flatnonzero((close_t % 1_800_000 == 0) & (seg_pos >= 2016) & (seg_left >= HOLD + 1))
    cost = 0.0007 if sym in BIG else 0.0012
    f = f.iloc[idx].copy()
    f["r_long"] = [outcome(o, h, l, c, atr, i, 1, cost) for i in idx]
    f["r_short"] = [outcome(o, h, l, c, atr, i, -1, cost) for i in idx]
    f["risk_frac"] = STOP * atr[idx] / o[idx + 1]
    f["cost_r_side"] = cost / f["risk_frac"]
    f["t"] = close_t[idx]
    return f


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    files = [src / f"{s}.csv.gz" for s in sys.argv[3:]] or sorted(src.glob("*.csv.gz"))
    for p in files:
        out = dst / p.name
        if out.exists() or not p.exists():
            continue
        f = build(p)
        f.to_csv(out, index=False, float_format="%.6g")
        print(p.name, len(f), flush=True)


if __name__ == "__main__":
    main()
