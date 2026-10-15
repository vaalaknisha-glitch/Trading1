"""Ротация сильных/слабых (FINDINGS §5) на ВСЕХ USDT-перпетуалах Binance, включая удалённые.

Данные: binance_all/ (download_binance_archive.py). Логика сигнала — как robust2.py:
смесь 7/14/30 дней, топ/низ 20 %, вес 1/волатильность(30 д), 7 смещённых траншей, ребаланс раз в неделю,
решение по закрытию дня t, применение с дня t+1, издержки 0.07 % / 0.12 % за сторону, фактический funding.

Сравниваются две выборки на одних и тех же данных:
  SURVIVORS — сегодняшний топ-40 по обороту (как в старой проверке, с ошибкой выжившего);
  POINT-IN-TIME — на каждый день топ-40 по среднему обороту за прошлые 30 дней, из всех монет,
                  торговавшихся в тот день (как делает живой бот), включая потом удалённые.
Удалённая монета закрывается по последней цене (дни с нулевым объёмом = торговли нет).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TradeGuard"))
try:
    from backend.rotation.config import EXCLUDED_BASES, MAJORS
except Exception:  # noqa: BLE001 — скрипт должен работать и без пакета
    MAJORS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"}
    EXCLUDED_BASES = set()

DATA = Path(__file__).with_name("binance_all")
OUT = Path(__file__).with_name("rotation_survivorship_out")
TOP_N, MIN_AGE, LOOKBACKS, Q, REB, VOLW = 40, 30, (7, 14, 30), 0.2, 7, 30


def is_tradfi(d: pd.DataFrame) -> bool:
    """Акции/ETF/сырьё (Binance TradFi-перпетуалы, с конца 2025): в выходные оборот падает в 2–20 раз,
    у криптомонет — нет (граница 0.55 проверена по списку: крипто ≥0.55, TradFi ≤0.53)."""
    d = d[d.quote_volume > 0]
    if d.index[0] < pd.Timestamp("2025-11-01", tz="UTC") or len(d) < 14:
        return False
    we = d.index.dayofweek >= 5
    return d.quote_volume[we].median() / d.quote_volume[~we].median() < 0.55


def load():
    closes, qv = {}, {}
    for f in sorted((DATA / "klines_1d").glob("*.csv.gz")):
        s = f.name[:-7]
        base = s[:-4]
        stripped = base.lstrip("0123456789")  # 1000PEPE -> PEPE
        if base in EXCLUDED_BASES or stripped in EXCLUDED_BASES:
            continue
        d = pd.read_csv(f, usecols=["open_time", "close", "quote_volume"])
        d.index = pd.to_datetime(d.open_time, unit="ms", utc=True).dt.normalize()
        d = d[~d.index.duplicated(keep="last")]
        if is_tradfi(d):
            continue
        closes[s], qv[s] = d.close, d.quote_volume
    dc = pd.DataFrame(closes).sort_index()
    qv = pd.DataFrame(qv).reindex(dc.index)
    fund = {}
    for f in sorted((DATA / "funding").glob("*.csv.gz")):
        s = f.name[:-7]
        if s not in dc.columns:
            continue
        d = pd.read_csv(f)
        idx = pd.to_datetime(d.calc_time, unit="ms", utc=True).dt.normalize()
        fund[s] = pd.Series(d.funding_rate.values, index=idx).groupby(level=0).sum()
    dfund = pd.DataFrame(fund).reindex(index=dc.index, columns=dc.columns).fillna(0.0)
    return dc, qv, dfund


def main():
    dc, qv, dfund = load()
    traded = dc.notna() & (qv > 0)
    # После последней торговой свечи цена «замораживается» нулём объёма — такие дни не торгуются.
    dc = dc.where(traded)
    dret = np.log(dc).diff()
    age = traded.cumsum()
    vol = dret.rolling(VOLW, min_periods=VOLW - 5).std()
    ivol = 1 / vol
    cost_rate = pd.Series({s: (0.0007 if s in MAJORS else 0.0012) for s in dc.columns})
    turn30 = qv.where(traded).rolling(30, min_periods=20).mean()

    base_ok = traded & (age > MIN_AGE)
    rk_turn = turn30.where(base_ok).rank(axis=1, ascending=False)
    pit = base_ok & (rk_turn <= TOP_N)
    last_day = dc.index[-2]
    today_top = turn30.loc[last_day].where(base_ok.loc[last_day]).nlargest(TOP_N).index
    surv = base_ok & dc.columns.isin(today_top)[None, :]

    lc = np.log(dc)

    def tranche(score, elig):
        sc = score.where(elig)
        rk = sc.rank(axis=1, pct=True)
        side = (rk >= 1 - Q).astype(float) - (rk <= Q).astype(float)
        side = side.where(sc.notna(), 0)
        ws = []
        for o in range(REB):
            keep = (np.arange(len(side)) + o) % REB == 0
            w = side.where(pd.Series(keep, index=side.index), np.nan).ffill() * ivol
            w = w.where(elig, 0).fillna(0)
            ws.append(w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0))
        return sum(ws) / REB

    def weights(elig):
        return sum(tranche(lc.diff(L), elig) for L in LOOKBACKS) / len(LOOKBACKS)

    def run(w, elig, cost_mult=1.0, legs="both"):
        if legs == "long":
            w = w.clip(lower=0)
        elif legs == "short":
            w = w.clip(upper=0)
        w = w.where(elig, 0).fillna(0)
        if legs == "both":
            w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        else:
            w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 0.5
        wl = w.shift(1).fillna(0)
        r = np.expm1(dret.fillna(0))       # после удаления монеты доход 0 → позиция закрыта по последней цене
        gross = wl * r
        fundpnl = -(wl * dfund)
        cost = (w.diff().abs().fillna(w.abs()) * cost_rate * cost_mult).shift(1).fillna(0)
        net = gross + fundpnl - cost
        return net, gross.sum(axis=1), fundpnl.sum(axis=1), cost.sum(axis=1)

    def stats(n, g=None, f=None, c=None):
        n = n.dropna()
        eq = (1 + n).cumprod()
        m = n.resample("ME").sum()
        ys = {str(y): round(v * 365, 3) for y, v in n.groupby(n.index.year).mean().items()}
        out = dict(ann=n.mean() * 365, sharpe=n.mean() / n.std() * np.sqrt(365), maxdd=(eq / eq.cummax() - 1).min(),
                   mpos=(m > 0).mean(), years=ys)
        if g is not None:
            out.update(gross_ann=g.mean() * 365, fund_ann=f.mean() * 365, cost_ann=c.mean() * 365)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}

    res, extra = {}, {}
    periods = {"old_window": ("2023-12-15", None), "full": ("2021-01-01", None)}
    for uname, elig in [("SURVIVORS", surv), ("POINT-IN-TIME", pit)]:
        w = weights(elig)
        for pname, (a, b) in periods.items():
            net, g, f, c = run(w, elig)
            res[f"{uname} {pname}"] = stats(net.sum(axis=1)[a:b], g[a:b], f[a:b], c[a:b])
        a = periods["full"][0]
        net, *_ = run(w, elig, cost_mult=2.0)
        res[f"{uname} full x2 costs"] = stats(net.sum(axis=1)[a:])
        for legs in ("long", "short"):
            net, *_ = run(w, elig, legs=legs)
            res[f"{uname} full {legs} leg only"] = stats(net.sum(axis=1)[a:])
        net, *_ = run(w, elig)
        contrib = net[a:].sum().sort_values()
        extra[uname] = {"best5": contrib.tail(5).round(3).to_dict(), "worst5": contrib.head(5).round(3).to_dict()}
        drop = net[a:].drop(columns=contrib.tail(3).index).sum(axis=1)
        res[f"{uname} full without best 3 coins"] = stats(drop)
        if uname == "POINT-IN-TIME":
            held = (w.shift(1).fillna(0) != 0)
            dl = [s for s in dc.columns if dc[s].last_valid_index() is not None and dc[s].last_valid_index() < last_day - pd.Timedelta(days=7)]
            dl_net = net[dl][a:].sum()
            extra["delisted"] = {"coins_in_universe_ever": int(pit[dl].any().sum()), "coins_held_ever": int(held[dl].any().sum()),
                                 "pnl_from_delisted": round(float(dl_net.sum()), 3),
                                 "worst_delisted": dl_net.sort_values().head(5).round(3).to_dict()}
            extra["universe_coins_ever"] = int(pit.any().sum())
            extra["survivors_share_of_pit_days"] = round(float((pit & surv).sum().sum() / pit.sum().sum()), 3)

    # Профиль compact живого бота: топ-20 по обороту, 8 лонг / 8 шорт по среднему рангу 7/14/30, один ребаланс
    # в неделю (без траншей → результат зависит от дня недели, показываем все 7 вариантов), плечо 2x.
    rk20 = turn30.where(base_ok).rank(axis=1, ascending=False)
    for uname, el20 in [("SURVIVORS", base_ok & dc.columns.isin(turn30.loc[last_day].where(base_ok.loc[last_day]).nlargest(20).index)[None, :]),
                        ("POINT-IN-TIME", base_ok & (rk20 <= 20))]:
        score = sum(lc.diff(L).where(el20).rank(axis=1, pct=True) for L in LOOKBACKS) / len(LOOKBACKS)
        score = score.where(ivol.notna())
        r_hi = score.rank(axis=1, ascending=False)
        r_lo = score.rank(axis=1, ascending=True)
        side = (r_hi <= 8).astype(float) - (r_lo <= 8).astype(float)
        side = side.where(score.notna().sum(axis=1).ge(16), 0, axis=0)
        variants = {}
        for o in range(REB):
            keep = (np.arange(len(side)) + o) % REB == 0
            w = side.where(pd.Series(keep, index=side.index), np.nan).ffill() * ivol
            net, *_ = run(w.fillna(0), el20)
            variants[o] = stats(2 * net.sum(axis=1)["2021-01-01":])
        anns = [v["ann"] for v in variants.values()]
        res[f"{uname} compact 2x (median weekday)"] = sorted(variants.values(), key=lambda v: v["ann"])[3]
        extra[f"{uname}_compact_ann_by_weekday"] = anns

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"results": res, "extra": extra}, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 250)
    df = pd.DataFrame(res).T
    print(df.drop(columns=["years"]).to_string())
    print(df["years"].to_string())
    print(json.dumps(extra, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
