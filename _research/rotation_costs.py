"""Как снизить издержки ротации `paper` (очередь, задача 3). Честная выборка из rotation_survivorship.py.

Симуляция повторяет живой движок backend/rotation/engine.py: позиции держатся количеством (веса дрейфуют с ценой),
7 траншей, вес транша фиксируется в день его ребаланса, целевой портфель = среднее траншей с gross 1,
сделка только если отклонение > max(min_trade, band × цель) (открытие/закрытие — всегда).

Варианты: зона нечувствительности band (живой 10 %), период ребаланса (7 / 14 дней), исполнение
(taker 0.07/0.12 % за сторону как сейчас; лимитные ордера — Bybit maker 0.02 % + доля недоисполнений,
добираемых по рынку).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import rotation_survivorship as rs

OUT = Path(__file__).with_name("rotation_survivorship_out")
START = "2021-01-01"


def prepare(top_n=40):
    dc, qv, dfund = rs.load()
    traded = dc.notna() & (qv > 0)
    dc = dc.where(traded)
    dret = np.log(dc).diff()
    age = traded.cumsum()
    ivol = 1 / dret.rolling(rs.VOLW, min_periods=rs.VOLW - 5).std()
    turn30 = qv.where(traded).rolling(30, min_periods=20).mean()
    base_ok = traded & (age > rs.MIN_AGE)
    pit = base_ok & (turn30.where(base_ok).rank(axis=1, ascending=False) <= top_n)
    lc = np.log(dc)
    fresh = 0
    for L in rs.LOOKBACKS:
        sc = lc.diff(L).where(pit)
        rk = sc.rank(axis=1, pct=True)
        side = ((rk >= 1 - rs.Q).astype(float) - (rk <= rs.Q).astype(float)).where(sc.notna(), 0)
        w = (side * ivol).fillna(0)
        fresh = fresh + w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fresh = fresh / len(rs.LOOKBACKS)
    majors = dc.columns.isin(list(rs.MAJORS))
    return dc, dfund, traded, fresh, majors


def target_weights(fresh, traded, reb, tranches):
    parts = []
    for o in range(tranches):
        off = o * reb // tranches
        keep = (np.arange(len(fresh)) + off) % reb == 0
        parts.append(fresh.where(pd.Series(keep, index=fresh.index), np.nan).ffill().fillna(0))
    tgt = (sum(parts) / tranches).where(traded, 0)
    return tgt.div(tgt.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def simulate(dc, dfund, traded, tgt, majors, band=0.10, min_trade=2 / 1000, cost_major=0.0007, cost_other=0.0012):
    """Доходность по дням; веса в долях капитала (min_trade — доля капитала, 2 USDT от 1000)."""
    r = np.expm1(np.log(dc).diff()).fillna(0).values
    f = dfund.values
    T = tgt.values
    tr = traded.values
    cr = np.where(majors, cost_major, cost_other)
    w = np.zeros(T.shape[1])
    out = np.zeros((len(T), 4))           # net, price, funding, cost
    for t in range(len(T)):
        pr = float(w @ r[t])
        fu = -float(w @ f[t])
        g = 1 + pr + fu
        w = w * (1 + r[t]) / g if g > 0 else np.zeros_like(w)
        tgt_t = T[t]
        diff = tgt_t - w
        opening = (w == 0) & (tgt_t != 0)
        closing = (tgt_t == 0) & (w != 0)
        do = opening | closing | (np.abs(diff) >= np.maximum(min_trade, band * np.abs(tgt_t)))
        do &= np.abs(diff) > 1e-12
        cost = float((np.abs(diff[do]) * cr[do]).sum())
        w[do] = tgt_t[do]
        out[t] = (pr + fu - cost, pr, fu, cost)
        w = w / (1 - cost) if cost < 1 else w
    return pd.DataFrame(out, index=dc.index, columns=["net", "price", "fund", "cost"])


def stats(d):
    d = d[START:]
    n = d.net
    eq = (1 + n).cumprod()
    ys = {str(y): round(v * 365 * 100, 1) for y, v in n.groupby(n.index.year).mean().items()}
    return dict(ann=round(n.mean() * 365 * 100, 1), sharpe=round(n.mean() / n.std() * np.sqrt(365), 2),
                maxdd=round((eq / eq.cummax() - 1).min() * 100, 1), cost=round(d.cost.mean() * 365 * 100, 1),
                fund=round(d.fund.mean() * 365 * 100, 1), years=ys)


def main():
    dc, dfund, traded, fresh, majors = prepare()
    res = {}
    taker = dict(cost_major=0.0007, cost_other=0.0012)
    # лимитный ордер: maker 0.02 %; доля p не исполняется и добирается по рынку (taker + проскальзывание)
    def limit(p):
        return dict(cost_major=(1 - p) * 0.0002 + p * 0.0007, cost_other=(1 - p) * 0.0002 + p * 0.0012)
    for reb, tranches in [(7, 7), (14, 7), (14, 14), (7, 1)]:
        tgt = target_weights(fresh, traded, reb, tranches)
        for band in (0.0, 0.10, 0.25, 0.50):
            res[f"reb {reb}d/{tranches}tr band {band:.0%} taker"] = stats(simulate(dc, dfund, traded, tgt, majors, band, **taker))
        for p in (0.3, 0.5):
            for band in (0.10, 0.25):
                res[f"reb {reb}d/{tranches}tr band {band:.0%} limit(miss {p:.0%})"] = stats(simulate(dc, dfund, traded, tgt, majors, band, **limit(p)))
    OUT.mkdir(exist_ok=True)
    (OUT / "costs.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    df = pd.DataFrame(res).T
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(df.to_string())


if __name__ == "__main__":
    main()
