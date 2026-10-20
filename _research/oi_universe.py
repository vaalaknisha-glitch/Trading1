"""Состав монет по месяцам для проверки OI: топ-40 по обороту за 30 дней до начала месяца (как сканер).

Без ошибки выжившего: берутся все USDT-перпетуалы Binance, включая удалённые. Исключены стейблкоины и
TradFi (оборот в выходные < 0.55 от будних, как в ротации), монеты моложе 30 дней.
Запуск: python oi_universe.py <binance_all/klines_1d> <out.csv> [--from 2023-01 --to 2026-09 --size 40]
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

STABLE = {"USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "DAIUSDT", "USDEUSDT", "EURUSDT"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--from", dest="start", default="2023-01")
    ap.add_argument("--to", dest="end", default="2026-09")
    ap.add_argument("--size", type=int, default=40)
    a = ap.parse_args()
    turn = {}
    for p in Path(a.src).glob("*USDT.csv.gz"):
        sym = p.name.split(".")[0]
        if sym in STABLE:
            continue
        d = pd.read_csv(p, usecols=["open_time", "quote_volume"])
        if d.empty:
            continue
        turn[sym] = d.set_index(d.open_time // 86_400_000).quote_volume
    rows = []
    for m in pd.period_range(a.start, a.end, freq="M"):
        day0 = int(dt.datetime(m.year, m.month, 1, tzinfo=dt.timezone.utc).timestamp() // 86400)
        score = {}
        for sym, s in turn.items():
            w = s.loc[day0 - 30:day0 - 1]
            if len(w) < 30 or s.index.min() > day0 - 30:
                continue
            days = w.index.to_numpy()
            weekend = ((days + 3) % 7) >= 5
            we, wd = w[weekend], w[~weekend]
            # TradFi на Binance появились с 11.2025 (как TRADFI_SINCE_DAY в ротации).
            if s.index.min() >= 20393 and len(we) >= 2 and len(wd) >= 5 and we.median() < 0.55 * wd.median():
                continue
            score[sym] = float(w.mean())
        for sym in sorted(score, key=score.get, reverse=True)[:a.size]:
            rows.append(dict(month=str(m), sym=sym))
    u = pd.DataFrame(rows)
    u.to_csv(a.out, index=False)
    print(len(u), "строк,", u.sym.nunique(), "монет")


if __name__ == "__main__":
    main()
