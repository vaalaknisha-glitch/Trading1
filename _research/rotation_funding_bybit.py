"""Сверка funding Bybit с Binance и пересчёт ротации `paper` с funding Bybit (FINDINGS §15).

Данные: bybit_funding/ (fetch_bybit_funding.py, запускается на Windows) и binance_all/.
У Bybit история есть только по монетам, которые торгуются сейчас, поэтому три варианта:
  BINANCE — как в §14; MIXED — funding Bybit, где он есть, иначе Binance;
  NO_FUNDING — без funding вообще (нижняя граница).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import rotation_costs as rc

BYBIT = Path(__file__).with_name("bybit_funding")
OUT = Path(__file__).with_name("rotation_survivorship_out")


def load_bybit(index, columns):
    alias = {"SHIB1000USDT": "1000SHIBUSDT"}
    out = {}
    for f in BYBIT.glob("*.csv.gz"):
        s = alias.get(f.name[:-7], f.name[:-7])
        if s not in columns:
            continue
        d = pd.read_csv(f)
        if d.empty:
            continue
        idx = pd.to_datetime(d.calc_time, unit="ms", utc=True).dt.normalize()
        out[s] = pd.Series(d.funding_rate.values, index=idx).groupby(level=0).sum()
    return pd.DataFrame(out).reindex(index=index, columns=columns)


def main():
    dc, dfund, traded, fresh, majors = rc.prepare()
    by = load_bybit(dc.index, dc.columns)
    tgt = rc.target_weights(fresh, traded, 7, 7)
    held = tgt.shift(1).fillna(0) != 0
    both = by.notna() & held & (dfund.index >= pd.Timestamp(rc.START, tz="UTC"))[:, None]
    a, b = dfund.where(both).stack(), by.where(both).stack()
    cov = held & (dfund.index >= pd.Timestamp(rc.START, tz="UTC"))[:, None]
    # funding-доход позиции: шорт получает funding, лонг платит
    side = np.sign(tgt.shift(1).fillna(0))
    inc_bn = (-(side * dfund)).where(both).stack()
    inc_by = (-(side * by)).where(both).stack()
    cmp = {
        "coin_days_held": int(cov.sum().sum()),
        "share_with_bybit_data": round(float(both.sum().sum() / cov.sum().sum()), 3),
        "corr_daily": round(float(pd.concat([a, b], axis=1).astype(float).corr().iloc[0, 1]), 3),
        "mean_daily_binance_%": round(a.mean() * 100, 4), "mean_daily_bybit_%": round(b.mean() * 100, 4),
        "position_income_binance_%/day": round(inc_bn.mean() * 100, 4),
        "position_income_bybit_%/day": round(inc_by.mean() * 100, 4),
        "income_by_year_binance_vs_bybit_%/day": {
            str(y): [round(inc_bn[inc_bn.index.get_level_values(0).year == y].mean() * 100, 4),
                     round(inc_by[inc_by.index.get_level_values(0).year == y].mean() * 100, 4)]
            for y in range(2021, 2027)},
    }
    mixed = by.fillna(dfund).fillna(0)
    res = {}
    for lab, fund in [("BINANCE", dfund), ("MIXED (Bybit где есть)", mixed), ("NO_FUNDING", dfund * 0)]:
        for band, cost in [(0.10, {}), (0.25, dict(cost_major=0.5 * 0.0002 + 0.5 * 0.0007, cost_other=0.5 * 0.0002 + 0.5 * 0.0012))]:
            name = f"{lab}, " + ("как сейчас" if band == 0.10 else "лимитки+band25%")
            res[name] = rc.stats(rc.simulate(dc, fund, traded, tgt, majors, band, **cost))
    OUT.mkdir(exist_ok=True)
    (OUT / "funding_bybit.json").write_text(json.dumps({"compare": cmp, "results": res}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(cmp, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(pd.DataFrame(res).T.to_string())


if __name__ == "__main__":
    main()
