"""Closed trades of the 5m scanner (multi_market) as Bybit-style position cards, and a replay of the same
trades with a chosen deposit / margin per trade / leverage.

Read-only: state.sqlite is opened with mode=ro. Nothing is written anywhere.

Replay rules ("my deposit" mode):
- trades are taken in the order the scanner opened them; each gets its own isolated margin: the given margin per trade
  (capped by the free balance), or the whole free balance when no margin is given (position size = margin x leverage);
  at most max_positions are open at once (the scanner's own limit is 8);
  if the position would be under the Bybit minimum order (5 USDT notional) the trade is skipped;
- entry/exit prices are the scanner's (already include its slippage); fees = taker fee on the entry and on market exits
  (stop, model exit, time), maker fee on a target exit (a resting limit take-profit);
- liquidation (isolated): adverse move >= 1/leverage - maintenance margin rate. The worst price inside a trade is
  rebuilt from the scanner's 5m candles closed after the entry (close + ATR + wick shares), so it is an estimate,
  capped at the initial stop: the stop is on the exchange, so the price cannot go past it without closing the trade,
  unless the actual exit was worse (a gap through the stop). So a liquidation happens only when the stop is farther
  than the liquidation price (flagged per trade as stop_beyond_liq) or the exit itself is beyond it; for GAPPED trades
  the quotes had holes and the real path is unknown;
- funding is not included (the scanner holds at most 6 h, ~0-1 settlements).
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time

DB = Path(__file__).resolve().parents[2] / "data" / "multi_market" / "state.sqlite"
MIN_NOTIONAL = 5.0  # Bybit minimum order, USDT
_cache: dict = {}
_lock = threading.Lock()


def _candle_range(price: float, f: dict) -> tuple[float, float]:
    """(low, high) of a 5m candle from its close and stored shape features; fallback: close +- 1 ATR/2."""
    atr = (f.get("f_5m_atr_fraction") or 0) * price
    body = abs(f.get("f_5m_body_atr") or 0) * atr
    share = 1 - (f.get("f_5m_upper_wick_fraction") or 0) - (f.get("f_5m_lower_wick_fraction") or 0)
    loc = f.get("f_5m_close_location")
    if share > 0.1 and loc is not None and body > 0:
        rng = body / share
        low = price - loc * rng
        return low, low + rng
    return price - atr / 2, price + atr / 2


def _trade(db: sqlite3.Connection, tid: int, t: dict) -> dict:
    d = 1 if t["side"] == "LONG" else -1
    worst = t["exit"]
    for (price, feats) in db.execute("SELECT price, features FROM samples WHERE symbol=? AND t>? AND t<=?",
                                     (t["symbol"], t["opened"], t["closed"] + 300)):
        try:
            low, high = _candle_range(price, json.loads(feats))
        except Exception:
            low = high = price
        worst = min(worst, low) if d == 1 else max(worst, high)
    ret = d * (t["exit"] - t["entry"]) / t["entry"]
    stop = t.get("initial_stop")
    stop_dist = abs(t["entry"] - stop) / t["entry"] if stop else None
    adverse = max(0.0, -d * (worst - t["entry"]) / t["entry"])
    if stop_dist:
        adverse = min(adverse, max(stop_dist, -ret))
    return dict(id=tid, symbol=t["symbol"], side=t["side"], entry=t["entry"], exit=t["exit"], qty=t["qty"],
                opened=t["opened"], closed=t["closed"], reason=t.get("reason"), gapped=t.get("quality") == "GAPPED",
                pnl=t.get("pnl", 0.0), fees=t.get("fees", 0.0),
                adverse=adverse, ret=ret, stop_dist=stop_dist, entry_values_r=_entry_values(t))


def _entry_values(t: dict) -> dict | None:
    """What the entry model expected for LONG and SHORT at this entry, in R after costs (None: not stored or no model)."""
    v = (t.get("decision") or {}).get("entry_values_r") or {}
    out = {k: float(v[k]) for k in ("LONG", "SHORT") if isinstance(v.get(k), (int, float))}
    return out or None


def _load() -> list[dict]:
    """All closed trades, oldest first. Computed trades are kept in memory; only new ids are read (the scanner may run)."""
    if not DB.exists():
        return []
    with _lock:
        done: dict = _cache.setdefault("by_id", {})
        db = sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
        try:
            last = max(done, default=0)
            for tid, body in db.execute("SELECT id, body FROM trades WHERE id>? AND closed IS NOT NULL ORDER BY id",
                                        (last,)):
                t = json.loads(body)
                if all(k in t for k in ("entry", "exit", "qty", "opened", "closed", "side")):
                    done[tid] = _trade(db, tid, t)
        finally:
            db.close()
        return sorted(done.values(), key=lambda t: t["opened"])


def _stats(rows: list[dict], start: float) -> dict:
    taken = [r for r in rows if not r.get("skipped")]
    eq = peak = start
    # Results are realised at close, so the equity curve (and drawdown) follows the close order.
    dd = 0.0
    for r in sorted(taken, key=lambda r: r["closed"]):
        eq += r["pnl"]
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1 if peak > 0 else 0)
    wins = sum(r["pnl"] > 0 for r in taken)
    now = time.time()
    first = min((r["opened"] for r in rows), default=None)
    periods = {k: {"pnl": sum(r["pnl"] for r in taken if r["closed"] >= now - d * 86400),
                   "trades": sum(r["closed"] >= now - d * 86400 for r in taken),
                   "full": first is not None and first <= now - d * 86400}  # False: history is shorter than the period
               for k, d in (("day", 1), ("month", 30), ("quarter", 90), ("year", 365))}
    return {"trades": len(taken), "skipped": len(rows) - len(taken), "pnl": sum(r["pnl"] for r in taken),
            "fees": sum(r["fees"] for r in taken), "win_rate": wins / len(taken) if taken else None,
            "start": start, "end": eq, "max_dd": dd, "liquidations": sum(bool(r.get("liquidated")) for r in taken),
            "stop_beyond_liq": sum(bool(r.get("stop_beyond_liq")) for r in taken),
            "gapped_pnl": sum(r["pnl"] for r in taken if r["gapped"]),
            "clean_pnl": sum(r["pnl"] for r in taken if not r["gapped"]),
            "first_opened": first, "periods": periods}


def report(mode: str = "sim", deposit: float = 20, margin: float | None = None, leverage: float = 10, fee: float = 0.055,
           fee_maker: float | None = None, mmr: float = 0.5, since: float = 0, clean_only: bool = False, max_positions: int = 8) -> dict:
    trades = [t for t in _load() if t["closed"] >= since and not (clean_only and t["gapped"])]
    if mode == "scanner":  # as the scanner actually traded: 1x, risk 1 USDT per trade, notional <= 100
        rows = [dict(t, leverage=1, margin=t["entry"] * t["qty"], notional=t["entry"] * t["qty"],
                     roi=t["pnl"] / (t["entry"] * t["qty"]), liquidated=False) for t in trades]
        return {"mode": mode, "stats": _stats(rows, 1000.0), "trades": rows[::-1]}

    fee_r, liq = fee / 100, 1 / leverage - mmr / 100
    maker_r = fee_r if fee_maker is None else fee_maker / 100
    events = sorted([(t["opened"], 1, i) for i, t in enumerate(trades)] + [(t["closed"], 0, i) for i, t in enumerate(trades)])
    balance, used, rows = deposit, {}, [None] * len(trades)
    for _, is_open, i in events:  # closes before opens at the same timestamp
        t = trades[i]
        if is_open:
            free = balance - sum(used.values())
            m = free if margin is None else min(margin, free)
            if m * leverage < MIN_NOTIONAL or len(used) >= max_positions:
                rows[i] = dict(t, skipped=True, leverage=leverage, margin=0, notional=0, qty=0, pnl=0, fees=0, roi=0,
                               liquidated=False)
                continue
            used[i] = m
            n = m * leverage
            liquidated = t["adverse"] >= liq or t["ret"] <= -liq
            beyond = bool(t.get("stop_dist") and t["stop_dist"] >= liq)
            exit_r = maker_r if t.get("reason") == "TARGET" and not liquidated else fee_r
            # exit notional / entry notional: long 1+ret, short 1-ret (ret is the signed result of the trade)
            d = 1 if t["side"] == "LONG" else -1
            fees = n * fee_r + n * exit_r * (1 - d * liq if liquidated else 1 + d * t["ret"])
            pnl = -m if liquidated else max(n * t["ret"] - fees, -m)  # isolated: never lose more than the margin
            rows[i] = dict(t, skipped=False, leverage=leverage, margin=m, notional=n, qty=n / t["entry"], pnl=pnl,
                           fees=fees, roi=pnl / m, liquidated=liquidated, stop_beyond_liq=beyond,
                           exit=t["entry"] * (1 - liq) if liquidated and t["side"] == "LONG" else
                           t["entry"] * (1 + liq) if liquidated else t["exit"])
        elif i in used:
            balance += rows[i]["pnl"]
            used.pop(i)
    return {"mode": mode, "stats": _stats(rows, deposit), "liq_move": liq, "fee": fee, "fee_maker": fee_maker,
            "trades": rows[::-1]}
