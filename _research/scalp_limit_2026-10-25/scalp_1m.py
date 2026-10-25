"""Скальпинг лимитками на 1m свечах Binance (25.10.2026): ИИ сам выбирает, где поставить лимитку и с каким выходом.

Каждые 20 минут по каждой монете топ-40 месяца (oi_universe.py, без ошибки выжившего) ставится набор
кандидатов-лимиток в обе стороны: сетка отступов 0–3 ATR от цены и «уровни» (EMA 20/50/100/200/250/1200 1m, VWAP 4 ч,
POC и ближайшие плотности объёма за 4 ч, минимум/максимум 1 ч и 4 ч). Для каждого кандидата — 3 варианта выхода.

Исполнение (консервативно, очередь неизвестна):
- лимитка живёт W=10 минут; исполнена, только если цена прошла её насквозь хотя бы на PEN (1 б.п.): low <= L*(1-PEN);
- в минуту исполнения тейк невозможен, а стоп считается сработавшим, если low этой минуты ниже стопа (худший случай);
- дальше: гэп за стоп — выход по open; касание стопа — по стопу; стоп и тейк в одной минуте — стоп;
  тейк лимиткой — только если high >= TP*(1+PEN); иначе выход по рынку через H=20 минут после исполнения.
- комиссии Bybit: мейкер 0.02 %, тейкер 0.055 % + проскальзывание 0.02 % (стоп и выход по времени).
Неисполненная лимитка = 0. Funding не учитывается (удержание ≤ 30 мин).

  python scalp_1m.py build <root> <universe.csv> <out_dir>
  python scalp_1m.py wf <out_dir>
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

STEP = 20          # минут между решениями
W = 10             # жизнь лимитки, минут
H = 20             # удержание после исполнения, минут
PEN = 1e-4         # проход насквозь
MAKER, TAKER, SLIP = 0.0002, 0.00055, 0.0002
GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
LEVELS = ["ema20", "ema50", "ema100", "ema200", "ema250", "ema1200", "vwap240", "poc240", "hvn", "ext60", "ext240"]
EXITS = [(0.7, 1.0), (1.5, 1.5), (3.0, 2.0)]   # (тейк, стоп) в ATR от цены входа
MAXOFF = 6.0       # уровни дальше 6 ATR не берём


def ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def load(root: Path, sym: str, months: list[str]) -> pd.DataFrame | None:
    parts = [np.load(p) for m in months if (p := root / "m1" / sym / f"{sym}-{m}.npy").exists()]
    if not parts:
        return None
    a = np.concatenate(parts)
    a = a[np.unique(a[:, 0], return_index=True)[1]]
    d = pd.DataFrame(a, columns=["t", "o", "h", "l", "c", "v", "n", "tb"])
    d["t"] = d.t.astype(np.int64)
    grid = np.arange(d.t.iloc[0], d.t.iloc[-1] + 60, 60)
    return d.set_index("t").reindex(grid)


def state(d: pd.DataFrame, btc: pd.DataFrame | None) -> dict[str, np.ndarray]:
    c = d.c.ffill().to_numpy()
    h = d.h.fillna(d.c.ffill()).to_numpy()
    lo = d.l.fillna(d.c.ffill()).to_numpy()
    v = d.v.fillna(0).to_numpy()
    tb = d.tb.fillna(0).to_numpy()
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, prev) - np.minimum(lo, prev)
    s = {"c": c}
    s["atr"] = pd.Series(tr).rolling(30, min_periods=30).mean().to_numpy()
    s["atr240"] = pd.Series(tr).rolling(240, min_periods=240).mean().to_numpy()
    for n in (20, 50, 100, 200, 250, 1200):
        s[f"ema{n}"] = ema(c, n)
    tp = (h + lo + c) / 3
    pv = pd.Series(tp * v).rolling(240).sum().to_numpy()
    vv = pd.Series(v).rolling(240).sum().to_numpy()
    s["vwap240"] = pv / np.where(vv > 0, vv, np.nan)
    s["hi60"] = pd.Series(h).rolling(60).max().to_numpy()
    s["lo60"] = pd.Series(lo).rolling(60).min().to_numpy()
    s["hi240"] = pd.Series(h).rolling(240).max().to_numpy()
    s["lo240"] = pd.Series(lo).rolling(240).min().to_numpy()
    for k in (1, 5, 15, 60, 240):
        s[f"r{k}"] = c / np.r_[np.full(k, np.nan), c[:-k]] - 1
    vs = pd.Series(v)
    s["vol15"] = (vs.rolling(15).mean() / vs.rolling(1440, min_periods=600).mean()).to_numpy()
    s["vol60"] = (vs.rolling(60).mean() / vs.rolling(1440, min_periods=600).mean()).to_numpy()
    for k in (5, 15, 60):
        b = pd.Series(tb).rolling(k).sum()
        s[f"tb{k}"] = (b / vs.rolling(k).sum().replace(0, np.nan)).to_numpy() - 0.5
    s["tr_now"] = tr
    s["valid"] = d.c.notna().to_numpy()
    if btc is not None:
        bc = btc.c.reindex(d.index).ffill().to_numpy()
        for k in (5, 60):
            s[f"btc{k}"] = bc / np.r_[np.full(k, np.nan), bc[:-k]] - 1
    else:
        s["btc5"] = s["btc60"] = np.full(len(c), np.nan)
    s["h"], s["l"], s["o"] = d.h.to_numpy(), d.l.to_numpy(), d.o.to_numpy()
    s["tp"], s["v"] = tp, v
    return s


def profile(tp: np.ndarray, v: np.ndarray, i: int, c: float, atr: float) -> tuple[float, float, float]:
    """POC и ближайшие плотности (объём бина > 1.5× среднего) ниже/выше цены за 240 мин, шаг 0.25 ATR."""
    x, w = tp[i - 239:i + 1], v[i - 239:i + 1]
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    if len(x) < 100 or w.sum() <= 0 or not atr > 0:
        return np.nan, np.nan, np.nan
    b = np.floor((x - c) / (0.25 * atr)).astype(int)
    b -= b.min()
    hist = np.bincount(b, weights=w)
    off = np.floor((x.min() - c) / (0.25 * atr))
    centers = c + (np.arange(len(hist)) + off + 0.5) * 0.25 * atr
    poc = centers[hist.argmax()]
    dense = hist > 1.5 * hist[hist > 0].mean()
    below = centers[dense & (centers < c)]
    above = centers[dense & (centers > c)]
    return poc, (below.max() if len(below) else np.nan), (above.min() if len(above) else np.nan)


def simulate(s: dict, idx: np.ndarray, L: np.ndarray, side: int, tpd: np.ndarray, sld: np.ndarray):
    """side=+1 лонг (лимитка на покупку ниже), -1 шорт. Возвращает (net, gross) в долях цены, NaN — не исполнилась."""
    n = len(idx)
    lo, hi, op, cl = s["l"], s["h"], s["o"], s["c"]
    span = np.arange(1, W + H + 2)
    J = idx[:, None] + span[None, :]
    LO, HI, OP, CL = lo[J], hi[J], op[J], cl[J]
    if side < 0:   # зеркалим: шорт = лонг на отрицательной цене
        LO, HI, OP, CL, L = -HI, -LO, -OP, -CL, -L
    absL0 = np.abs(L)
    filled = LO[:, :W] <= (L - PEN * absL0)[:, None]
    has = filled.any(1)
    f = np.where(has, filled.argmax(1), 0)
    tp, sl = L + tpd, L - sld          # в зеркальных координатах всегда лонг: тейк выше, стоп ниже
    net = np.full(n, np.nan)
    gross = np.full(n, np.nan)
    rows = np.flatnonzero(has)
    if len(rows) == 0:
        return net, gross
    fr = f[rows]
    k = np.arange(H + 1)
    cols = fr[:, None] + k[None, :]          # минута исполнения + H минут
    lo2, hi2, op2, cl2 = LO[rows[:, None], cols], HI[rows[:, None], cols], OP[rows[:, None], cols], CL[rows[:, None], cols]
    Lr, tpr, slr = L[rows], tp[rows], sl[rows]
    absL = np.abs(Lr)
    stop_hit = lo2 <= slr[:, None]
    stop_hit[:, 0] = lo2[:, 0] <= slr          # в минуту исполнения — худший случай
    take_hit = hi2 >= (tpr + PEN * absL)[:, None]
    take_hit[:, 0] = False
    ev = stop_hit | take_hit
    first = np.where(ev.any(1), ev.argmax(1), H + 1)
    exitp = np.empty(len(rows))
    fee_out = np.empty(len(rows))
    r = np.arange(len(rows))
    fi = np.minimum(first, H)
    is_ev = first <= H
    is_stop = is_ev & stop_hit[r, fi]
    is_take = is_ev & ~is_stop
    gap = is_stop & (op2[r, fi] < slr) & (fi > 0)
    exitp[:] = cl2[:, H]
    exitp[is_stop] = slr[is_stop]
    exitp[gap] = op2[r, fi][gap]
    exitp[is_take] = tpr[is_take]
    fee_out[:] = TAKER + SLIP
    fee_out[is_take] = MAKER
    gross[rows] = (exitp - Lr) / absL
    net[rows] = gross[rows] - MAKER - fee_out
    return net, gross


def coin_job(args) -> str:
    root, sym, months, out = args
    p = out / f"{sym}.npz"
    if p.exists():
        return "skip"
    allm = sorted({str(q) for m in months for q in (pd.Period(m, "M") - 1, pd.Period(m, "M"), pd.Period(m, "M") + 1)
                   if str(q) <= "2026-09"})
    d = load(root, sym, allm)
    if d is None or len(d) < 5000:
        np.savez(p, empty=1)
        return "empty"
    btc = load(root, "BTCUSDT", allm) if sym != "BTCUSDT" else d
    s = state(d, btc)
    t = d.index.to_numpy()
    mon = pd.to_datetime(t, unit="s").to_period("M").astype(str)
    cand = np.flatnonzero(np.isin(mon, months) & (np.arange(len(t)) % STEP == 0))
    cand = cand[(cand > 1440) & (cand < len(t) - W - H - 3)]
    # окно будущего без пропусков и прошлое для профиля
    valid = s["valid"]
    cs = np.r_[0, np.cumsum(~valid)]
    ok = (cs[cand + W + H + 2] - cs[cand + 1] == 0) & (cs[cand + 1] - cs[cand - 239] == 0)
    ok &= np.isfinite(s["atr"][cand]) & (s["atr"][cand] > 0) & np.isfinite(s["atr240"][cand])
    idx = cand[ok]
    if len(idx) == 0:
        np.savez(p, empty=1)
        return "empty"
    c, atr = s["c"][idx], s["atr"][idx]
    prof = np.array([profile(s["tp"], s["v"], i, s["c"][i], s["atr"][i]) for i in idx])
    feats = {}
    for k in (1, 5, 15, 60, 240):
        feats[f"r{k}_atr"] = s[f"r{k}"][idx] * c / atr
    for k in ("ema20", "ema50", "ema100", "ema200", "ema250", "ema1200", "vwap240", "hi60", "lo60", "hi240", "lo240"):
        feats[f"d_{k}"] = (s[k][idx] - c) / atr
    feats["d_poc"] = (prof[:, 0] - c) / atr
    feats["atr_pct"] = atr / c
    feats["atr_ratio"] = atr / s["atr240"][idx]
    feats["cost_atr"] = (MAKER + TAKER + SLIP) * c / atr
    for k in ("vol15", "vol60", "tb5", "tb15", "tb60", "btc5", "btc60"):
        feats[k] = s[k][idx]
    feats["tr_now_atr"] = s["tr_now"][idx] / atr
    feats["hour"] = (t[idx] // 3600) % 24
    base = pd.DataFrame(feats)
    rows = []
    for side in (1, -1):
        lv = {"ema20": s["ema20"][idx], "ema50": s["ema50"][idx], "ema100": s["ema100"][idx],
              "ema200": s["ema200"][idx], "ema250": s["ema250"][idx], "ema1200": s["ema1200"][idx],
              "vwap240": s["vwap240"][idx], "poc240": prof[:, 0],
              "hvn": prof[:, 1] if side > 0 else prof[:, 2],
              "ext60": s["lo60"][idx] if side > 0 else s["hi60"][idx],
              "ext240": s["lo240"][idx] if side > 0 else s["hi240"][idx]}
        cands = [(f"g{g}", c - side * g * atr) for g in GRID] + list(lv.items())
        for ci, (name, L) in enumerate(cands):
            off = side * (c - L) / atr                 # >0 — лимитка «в свою пользу» (ниже цены для лонга)
            use = np.isfinite(L) & (off >= 0) & (off <= MAXOFF)
            if name.startswith("g"):
                use = np.isfinite(L)
            if not use.any():
                continue
            ii = np.flatnonzero(use)
            for ei, (a, b) in enumerate(EXITS):
                net, gross = simulate(s, idx[ii], L[ii], side, a * atr[ii], b * atr[ii])
                rows.append(pd.DataFrame({"pt": ii, "side": side, "cand": ci, "exit": ei, "off": off[ii],
                                          "net": net.astype(np.float32), "gross": gross.astype(np.float32)}))
    lab = pd.concat(rows, ignore_index=True)
    np.savez_compressed(p, t=t[idx], base=base.to_numpy(np.float32), base_cols=np.array(base.columns),
                        pt=lab.pt.to_numpy(np.int32), side=lab.side.to_numpy(np.int8), cand=lab.cand.to_numpy(np.int8),
                        exit=lab.exit.to_numpy(np.int8), off=lab.off.to_numpy(np.float32), net=lab.net.to_numpy(),
                        gross=lab.gross.to_numpy())
    return f"{len(idx)} pts {len(lab)} rows fill {np.isfinite(lab.net).mean():.2f}"


def build(root: Path, uni: str, out: Path) -> None:
    u = pd.read_csv(uni)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(root, sym, sorted(g.month), out) for sym, g in u.groupby("sym")]
    with Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(coin_job, jobs), 1):
            print(i, r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
