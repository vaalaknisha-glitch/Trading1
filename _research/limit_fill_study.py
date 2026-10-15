"""Исполнятся ли лимитные ордера ротации (FINDINGS §16). Данные потока Bybit: data/flow/{день}/trades_1s, ticker_1s.

Каждый час (как будто это момент ребаланса) по каждой монете и стороне:
  рынок — покупка по ask / продажа по bid сразу + taker 0.055 %;
  лимитка — заявка по лучшей своей цене (bid для покупки); считается исполненной, только если за окно W
  была сделка СТРОГО лучше цены заявки (очередь в стакане неизвестна — консервативно); maker 0.02 %;
  не исполнилась — добираем рынком в конце окна (там цена уже ушла: это и есть «неблагоприятный отбор»).
Издержки в % от mid в момент решения; положительное = платим.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TAKER, MAKER = 0.00055, 0.0002
WINDOWS_MIN = (1, 5, 15, 30, 60)


def load(root: Path, days):
    tr, tk = [], []
    for d in days:
        tr.append(pd.read_parquet(root / d / "trades_1s.parquet", columns=["symbol", "timestamp", "low", "high"]))
        tk.append(pd.read_parquet(root / d / "ticker_1s.parquet", columns=["symbol", "timestamp", "bid1Price", "ask1Price"]))
    return pd.concat(tr), pd.concat(tk)


def main(root: Path):
    days = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "trades_1s.parquet").exists())
    tr, tk = load(root, days)
    rows = []
    for sym, q in tk.groupby("symbol"):
        q = q.dropna().sort_values("timestamp")
        q = q[(q.bid1Price > 0) & (q.ask1Price >= q.bid1Price)]
        t = tr[tr.symbol == sym].sort_values("timestamp")
        if q.empty or t.empty:
            continue
        qt, bid, ask = q.timestamp.values, q.bid1Price.values, q.ask1Price.values
        tt, lo, hi = t.timestamp.values, t.low.values, t.high.values
        start = (qt[0] // 3_600_000 + 1) * 3_600_000
        for T in range(start, int(qt[-1]) - 3_600_000, 3_600_000):
            i = np.searchsorted(qt, T, side="right") - 1
            if i < 0 or T - qt[i] > 5000:
                continue
            b0, a0 = bid[i], ask[i]
            m0 = (b0 + a0) / 2
            for W in WINDOWS_MIN:
                T1 = T + W * 60_000
                j = np.searchsorted(qt, T1, side="right") - 1
                if T1 - qt[j] > 5000:
                    continue
                k0, k1 = np.searchsorted(tt, T, side="right"), np.searchsorted(tt, T1, side="right")
                wlo = lo[k0:k1].min() if k1 > k0 else np.inf
                whi = hi[k0:k1].max() if k1 > k0 else -np.inf
                for side in (1, -1):
                    taker = side * ((a0 if side > 0 else b0) - m0) / m0 + TAKER
                    filled = (wlo < b0) if side > 0 else (whi > a0)
                    if filled:
                        lim = side * ((b0 if side > 0 else a0) - m0) / m0 + MAKER
                    else:
                        lim = side * ((ask[j] if side > 0 else bid[j]) - m0) / m0 + TAKER
                    rows.append((sym, T, W, side, filled, taker, lim, (a0 - b0) / m0))
    df = pd.DataFrame(rows, columns=["symbol", "T", "W", "side", "filled", "taker", "limit", "spread"])
    out = df.groupby("W").agg(n=("filled", "size"), fill_rate=("filled", "mean"),
                              taker_cost_pct=("taker", "mean"), limit_cost_pct=("limit", "mean"),
                              limit_cost_median_pct=("limit", "median"), limit_cost_p90_pct=("limit", lambda x: x.quantile(0.9)))
    for c in ["taker_cost_pct", "limit_cost_pct", "limit_cost_median_pct", "limit_cost_p90_pct"]:
        out[c] = (out[c] * 100).round(4)
    out["fill_rate"] = out.fill_rate.round(3)
    print(f"дней: {days}, монет: {df.symbol.nunique()}, решений: {len(df) // len(WINDOWS_MIN)}")
    print(out.to_string())
    major = df.symbol.isin(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"])
    print((df[df.W == 15].groupby(major[df.W == 15])[["filled", "taker", "limit"]].mean() * [1, 100, 100]).round(4).rename(index={True: "крупные", False: "остальные"}))
    by_day = df[df.W == 15].assign(day=pd.to_datetime(df[df.W == 15]["T"], unit="ms").dt.date).groupby("day")[["filled", "taker", "limit"]].mean() * [1, 100, 100]
    print(by_day.round(4))
    return df


if __name__ == "__main__":
    main(Path(sys.argv[1]))
