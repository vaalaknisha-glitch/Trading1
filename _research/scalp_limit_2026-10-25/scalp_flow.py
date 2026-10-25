"""Скальпинг лимитками на секундах (25.10.2026): запись потока Bybit (trades_1s + ticker_1s), 11–24.10, ~35–68 монет.

Каждые 30 с по каждой монете — кандидаты-лимитки в обе стороны: на лучшей цене своей стороны (bid для покупки)
и глубже на 0.5/1/2 «хода» u (u = средний модуль изменения mid за 30 с за последние 30 мин), а также минимум/максимум
и VWAP последних 5 минут. Для каждого — 3 выхода (тейк/стоп в u), удержание до H=60 с после исполнения.

Исполнение (консервативно, очередь неизвестна):
- лимитка живёт W=30 с; исполнена, только если в какой-то секунде была сделка СТРОГО хуже её цены (low < L для покупки);
- в секунду исполнения тейк невозможен, стоп — если low этой секунды <= стопа (худший случай);
- стоп — рыночный: цена стопа минус спред, но не хуже low этой секунды; тейк — лимиткой, если high > TP;
- выход по времени — по bid (для лонга) через H секунд; мейкер 0.02 %, тейкер 0.055 %.
Неисполненная лимитка = 0.

  python scalp_flow.py build <flow_dir> <out_dir>
  python scalp_flow.py wf <out_dir> <report.json>
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

STEP, W, H = 30, 30, 60
MAKER, TAKER = 0.0002, 0.00055
OFFS = [0.0, 0.5, 1.0, 2.0]
LEVELS = ["ext300", "vwap300"]
CAND = [f"o{o}" for o in OFFS] + LEVELS
EXITS = [(0.5, 1.0), (1.0, 1.0), (2.0, 1.5)]
DIRECTIONAL = ("imb", "lgimb", "ret", "d_", "oi", "btc")


def roll_sum(x: np.ndarray, k: int) -> np.ndarray:
    c = np.r_[0.0, np.cumsum(x)]
    out = np.full(len(x), np.nan)
    out[k - 1:] = c[k:] - c[:-k]
    return out


def lag(x: np.ndarray, k: int) -> np.ndarray:
    return np.r_[np.full(k, np.nan), x[:-k]]


def grid(sym: str, tr: pd.DataFrame, tk: pd.DataFrame) -> dict | None:
    a = tk[tk.symbol == sym].drop_duplicates("timestamp").set_index("timestamp").sort_index()
    if len(a) < 20000:
        return None
    t0, t1 = a.index[0] // 1000, a.index[-1] // 1000
    g = np.arange(t0, t1 + 1) * 1000
    a = a.reindex(g)
    present = a.bid1Price.notna().to_numpy()
    # «свежесть» тикера: не больше 3 с без обновления
    lastseen = pd.Series(np.where(present, np.arange(len(g)), np.nan)).ffill().to_numpy()
    fresh = (np.arange(len(g)) - lastseen) <= 3
    a = a.ffill()
    b = tr[tr.symbol == sym].drop_duplicates("timestamp").set_index("timestamp").reindex(g)
    s = {"t": g // 1000, "bid": a.bid1Price.to_numpy(), "ask": a.ask1Price.to_numpy(), "oi": a.openInterest.to_numpy(),
         "fresh": fresh}
    for c in ("buy_usdt", "sell_usdt", "buy_count", "sell_count", "large_buy_usdt", "large_sell_usdt"):
        s[c] = b[c].fillna(0).to_numpy()
    s["hi"], s["lo"], s["last"], s["vwap"] = b.high.to_numpy(), b.low.to_numpy(), b["last"].to_numpy(), b.vwap.to_numpy()
    s["mid"] = (s["bid"] + s["ask"]) / 2
    return s


def features(s: dict, btc: dict | None) -> tuple[pd.DataFrame, np.ndarray]:
    mid = s["mid"]
    u = pd.Series(np.abs(mid - lag(mid, 30))).rolling(1800, min_periods=900).mean().to_numpy()
    vol = s["buy_usdt"] + s["sell_usdt"]
    f = {}
    for k in (5, 15, 60, 300):
        bs, ss = roll_sum(s["buy_usdt"], k), roll_sum(s["sell_usdt"], k)
        f[f"imb{k}"] = (bs - ss) / np.where(bs + ss > 0, bs + ss, np.nan)
    v60, v1800 = roll_sum(vol, 60), roll_sum(vol, 1800)
    f["vint60"] = v60 / (v1800 / 30)
    n = s["buy_count"] + s["sell_count"]
    f["nint60"] = roll_sum(n, 60) / (roll_sum(n, 1800) / 30)
    f["lgimb300"] = (roll_sum(s["large_buy_usdt"], 300) - roll_sum(s["large_sell_usdt"], 300)) / roll_sum(vol, 300)
    for k in (5, 15, 60, 300, 900):
        f[f"ret{k}"] = (mid - lag(mid, k)) / u
    spread = s["ask"] - s["bid"]
    f["spread_u"] = spread / u
    f["spread_bp"] = spread / mid * 1e4
    f["u_bp"] = u / mid * 1e4
    hi300 = pd.Series(s["hi"]).rolling(300, min_periods=30).max().to_numpy()
    lo300 = pd.Series(s["lo"]).rolling(300, min_periods=30).min().to_numpy()
    pv = roll_sum(np.nan_to_num(s["vwap"]) * vol, 300)
    vw300 = pv / np.where(roll_sum(vol, 300) > 0, roll_sum(vol, 300), np.nan)
    f["d_hi300"], f["d_lo300"], f["d_vwap300"] = (hi300 - mid) / u, (lo300 - mid) / u, (vw300 - mid) / u
    oi = s["oi"]
    f["oi60"], f["oi300"] = (oi / lag(oi, 60) - 1) * 1e4, (oi / lag(oi, 300) - 1) * 1e4
    if btc is not None:
        bm = pd.Series(btc["mid"], index=btc["t"]).reindex(s["t"]).ffill().to_numpy()
        for k in (5, 15, 60):
            f[f"btc{k}"] = (bm / lag(bm, k) - 1) * 1e4
    else:
        for k in (5, 15, 60):
            f[f"btc{k}"] = np.full(len(mid), np.nan)
    f["hour"] = (s["t"] // 3600) % 24
    lv = {"hi300": hi300, "lo300": lo300, "vw300": vw300, "u": u}
    return pd.DataFrame(f), lv


def simulate(s: dict, idx: np.ndarray, L: np.ndarray, side: int, tpd: np.ndarray, sld: np.ndarray):
    """Возвращает (net, gross) в долях цены; NaN — не исполнилась."""
    span = np.arange(1, W + H + 2)
    J = idx[:, None] + span[None, :]
    LO, HI, BID, ASK = s["lo"][J], s["hi"][J], s["bid"][J], s["ask"][J]
    if side < 0:
        LO, HI, BID, ASK, L = -HI, -LO, -ASK, -BID, -L
    filled = LO[:, :W] < L[:, None]
    has = filled.any(1)
    net = np.full(len(idx), np.nan)
    gross = np.full(len(idx), np.nan)
    rows = np.flatnonzero(has)
    if len(rows) == 0:
        return net, gross
    fr = filled[rows].argmax(1)
    k = np.arange(H + 1)
    cols = fr[:, None] + k[None, :]
    R = rows[:, None]
    lo2, hi2, bid2, ask2 = LO[R, cols], HI[R, cols], BID[R, cols], ASK[R, cols]
    Lr, tp, sl = L[rows], L[rows] + tpd[rows], L[rows] - sld[rows]
    stop = lo2 <= sl[:, None]
    take = hi2 > tp[:, None]
    take[:, 0] = False
    ev = stop | take
    first = np.where(ev.any(1), ev.argmax(1), H + 1)
    r = np.arange(len(rows))
    fi = np.minimum(first, H)
    is_ev = first <= H
    is_stop = is_ev & stop[r, fi]
    is_take = is_ev & ~is_stop
    exitp = bid2[:, H].copy()                    # выход по времени: продать по bid
    sp = (ask2 - bid2)[r, fi]
    stop_px = np.maximum(lo2[r, fi], sl - sp)    # стоп по рынку: спред хуже стопа, но не хуже low секунды
    exitp[is_stop] = stop_px[is_stop]
    exitp[is_take] = tp[is_take]
    fee_out = np.where(is_take, MAKER, TAKER)
    absL = np.abs(Lr)
    g = (exitp - Lr) / absL
    net[rows] = g - MAKER - fee_out
    gross[rows] = g
    return net, gross


def coin_job(args) -> str:
    flow, out, sym = args
    p = out / f"{sym}.npz"
    if p.exists():
        return "skip"
    tr, tk = load_sym(flow, sym)
    s = grid(sym, tr, tk)
    if s is None:
        np.savez(p, empty=1)
        return f"{sym} empty"
    btc = grid("BTCUSDT", *load_sym(flow, "BTCUSDT")) if sym != "BTCUSDT" else s
    F, lv = features(s, btc)
    n = len(s["t"])
    ok_now = s["fresh"] & np.isfinite(lv["u"]) & (lv["u"] > 0)
    fr = np.r_[0, np.cumsum(~s["fresh"])]
    idx = np.flatnonzero((s["t"] % STEP == 0) & ok_now)
    idx = idx[(idx > 1800) & (idx < n - W - H - 3)]
    idx = idx[fr[idx + W + H + 2] - fr[idx] == 0]       # будущее окно без провалов тикера
    if len(idx) == 0:
        np.savez(p, empty=1)
        return f"{sym} empty"
    u = lv["u"][idx]
    rows = []
    for side in (1, -1):
        best = s["bid"][idx] if side > 0 else s["ask"][idx]
        cands = [best - side * o * u for o in OFFS]
        cands.append(lv["lo300"][idx] if side > 0 else lv["hi300"][idx])
        cands.append(lv["vw300"][idx])
        for ci, L in enumerate(cands):
            off = side * (best - L) / u
            use = np.isfinite(L) & (off >= 0) & (off <= 6)
            ii = np.flatnonzero(use)
            if len(ii) == 0:
                continue
            for ei, (a, b) in enumerate(EXITS):
                net, gross = simulate(s, idx[ii], L[ii], side, a * u[ii], b * u[ii])
                rows.append(pd.DataFrame({"pt": ii, "side": side, "cand": ci, "exit": ei, "off": off[ii],
                                          "net": net.astype(np.float32), "gross": gross.astype(np.float32)}))
    lab = pd.concat(rows, ignore_index=True)
    base = F.iloc[idx].reset_index(drop=True)
    np.savez_compressed(p, t=s["t"][idx], base=base.to_numpy(np.float32), base_cols=np.array(base.columns),
                        **{k: lab[k].to_numpy() for k in ("pt", "side", "cand", "exit", "off", "net", "gross")})
    return f"{sym} {len(idx)} pts {len(lab)} rows fill {np.isfinite(lab.net).mean():.2f}"


def split(flow: Path, tmp: Path) -> list[str]:
    """Разложить дневные файлы по монетам (иначе не хватает памяти)."""
    tmp.mkdir(parents=True, exist_ok=True)
    acc: dict = {}
    for d in sorted(flow.glob("2026-*")):
        if not ((d / "trades_1s.parquet").exists() and (d / "ticker_1s.parquet").exists()):
            continue
        tr = pd.read_parquet(d / "trades_1s.parquet",
                             columns=["symbol", "timestamp", "buy_usdt", "sell_usdt", "buy_count", "sell_count",
                                      "large_buy_usdt", "large_sell_usdt", "high", "low", "last", "vwap"])
        tk = pd.read_parquet(d / "ticker_1s.parquet", columns=["symbol", "timestamp", "bid1Price", "ask1Price", "openInterest"])
        for sym, g in tr.groupby("symbol"):
            g.to_parquet(tmp / f"tr_{sym}_{d.name}.parquet")
        for sym, g in tk.groupby("symbol"):
            g.to_parquet(tmp / f"tk_{sym}_{d.name}.parquet")
        print("split", d.name, flush=True)
    return sorted({p.name.split("_")[1] for p in tmp.glob("tk_*.parquet")})


def load_sym(tmp: Path, sym: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = [pd.read_parquet(p) for p in sorted(tmp.glob(f"tr_{sym}_*.parquet"))]
    tk = [pd.read_parquet(p) for p in sorted(tmp.glob(f"tk_{sym}_*.parquet"))]
    tr = pd.concat(tr, ignore_index=True) if tr else pd.DataFrame(columns=["symbol", "timestamp", "buy_usdt", "sell_usdt",
                                                                          "buy_count", "sell_count", "large_buy_usdt",
                                                                          "large_sell_usdt", "high", "low", "last", "vwap"])
    return tr, pd.concat(tk, ignore_index=True)


def build(flow: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_by_sym"
    syms = split(flow, tmp)
    with Pool(3) as pool:
        for r in pool.imap_unordered(coin_job, [(tmp, out, s) for s in syms]):
            print(r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
