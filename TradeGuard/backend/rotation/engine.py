"""Deterministic daily PAPER accounting for the rotation strategy.

Day D is processed after its UTC daily candle closes (00:00 UTC of D+1):
1. mark positions to the close of D, charge/credit settled funding inside (D 00:00, D+1 00:00];
2. refresh tranches due today, average them into a target portfolio;
3. trade toward the target at the close of D, paying the configured cost rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import bisect
import math

import numpy as np

from .config import RotationConfig
from .strategy import last_rebalance_index, normalize, rebalances_today, tranche_weights

DAY_MS = 86_400_000


@dataclass
class MarketData:
    symbols: list[str]
    day_numbers: np.ndarray            # UTC days since epoch, ascending, contiguous
    closes: np.ndarray                 # [day, symbol]
    universe: np.ndarray               # bool [symbol]
    launch_day: np.ndarray             # int [symbol], day number of listing (or first candle)
    funding: dict[str, list[tuple[int, float]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {s: i for i, s in enumerate(self.symbols)}
        if len(self.day_numbers) > 1 and not np.all(np.diff(self.day_numbers) == 1):
            raise ValueError("day_numbers must be contiguous")
        self.first_idx = self.launch_day - int(self.day_numbers[0])
        self._fund_ts = {s: [x[0] for x in v] for s, v in self.funding.items()}

    def row(self, day_number: int) -> int:
        t = day_number - int(self.day_numbers[0])
        if not 0 <= t < len(self.day_numbers):
            raise KeyError(f"day {day_number} not in market data")
        return t

    def funding_sum(self, symbol: str, day_number: int) -> float:
        rows = self.funding.get(symbol)
        if not rows:
            return 0.0
        ts = self._fund_ts[symbol]
        lo, hi = day_number * DAY_MS, (day_number + 1) * DAY_MS
        a, b = bisect.bisect_right(ts, lo), bisect.bisect_right(ts, hi)
        return float(sum(r for _, r in rows[a:b]))


@dataclass
class PaperState:
    equity: float
    qty: dict[str, float] = field(default_factory=dict)
    last_price: dict[str, float] = field(default_factory=dict)
    tranches: dict[int, dict[str, float]] = field(default_factory=dict)
    last_day: int | None = None


@dataclass
class Trade:
    symbol: str
    qty: float
    price: float
    notional: float
    cost: float
    reason: str


@dataclass
class DayResult:
    day: int
    equity_before: float
    price_pnl: float
    funding_pnl: float
    costs: float
    equity: float
    gross_exposure: float
    net_exposure: float
    trades: list[Trade]
    positions: dict[str, tuple[float, float]]   # symbol -> (qty, price)
    target: dict[str, float]
    refreshed_tranches: list[int]
    notes: list[str]


def _weights_dict(symbols: list[str], w: np.ndarray) -> dict[str, float]:
    return {s: float(x) for s, x in zip(symbols, w) if x != 0}


def process_day(md: MarketData, day: int, state: PaperState, cfg: RotationConfig) -> DayResult:
    if state.last_day is not None and day != state.last_day + 1:
        raise ValueError(f"days must be processed in order: last={state.last_day}, got {day}")
    t = md.row(day)
    closes_t = md.closes[t]
    notes: list[str] = []
    eq0 = state.equity

    # 1. mark to market + funding
    price_pnl = funding_pnl = 0.0
    forced: list[str] = []
    for sym, q in list(state.qty.items()):
        i = md.index.get(sym)
        px = float(closes_t[i]) if i is not None and math.isfinite(closes_t[i]) else math.nan
        if not math.isfinite(px):
            forced.append(sym)
            notes.append(f"{sym}: нет цены закрытия, позиция закрыта по последней известной цене")
            continue
        price_pnl += q * (px - state.last_price[sym])
        funding_pnl -= q * px * md.funding_sum(sym, day)
        state.last_price[sym] = px
    equity = eq0 + price_pnl + funding_pnl

    # 2. tranches
    n = cfg.tranches
    refreshed = []
    for o in range(n):
        if o not in state.tranches or rebalances_today(day, o, cfg):
            idx = t if o in state.tranches else last_rebalance_index(md.day_numbers, t, o, cfg)
            w = tranche_weights(md.closes, idx, md.universe, md.first_idx, cfg)
            state.tranches[o] = _weights_dict(md.symbols, w)
            refreshed.append(o)
    target_vec = np.zeros(len(md.symbols))
    for o in range(n):
        for sym, w in state.tranches[o].items():
            i = md.index.get(sym)
            if i is not None:
                target_vec[i] += w / n
    tradable = np.isfinite(closes_t)
    target_vec[~tradable] = 0.0
    target_vec = normalize(target_vec, cfg.gross_leverage)
    target = _weights_dict(md.symbols, target_vec)

    # 3. trades
    trades: list[Trade] = []
    costs = 0.0
    for sym in forced:
        q = state.qty.pop(sym)
        px = state.last_price.pop(sym)
        c = abs(q * px) * cfg.cost_rate(sym)
        costs += c
        trades.append(Trade(sym, -q, px, -q * px, c, "NO_PRICE_CLOSE"))
    for sym in sorted(set(state.qty) | set(target)):
        i = md.index[sym]
        px = float(closes_t[i])
        cur_q = state.qty.get(sym, 0.0)
        tgt_n = target.get(sym, 0.0) * equity
        diff_n = tgt_n - cur_q * px
        closing = tgt_n == 0.0 and cur_q != 0.0
        opening = cur_q == 0.0 and tgt_n != 0.0
        if not (closing or opening) and abs(diff_n) < max(cfg.min_trade_usdt, cfg.band_frac * abs(tgt_n)):
            continue
        if abs(diff_n) < 1e-9:
            continue
        dq = diff_n / px
        c = abs(diff_n) * cfg.cost_rate(sym)
        costs += c
        reason = "CLOSE" if closing else ("OPEN" if opening else ("FLIP" if cur_q * tgt_n < 0 else "RESIZE"))
        trades.append(Trade(sym, dq, px, diff_n, c, reason))
        new_q = cur_q + dq
        if closing or abs(new_q * px) < 1e-9:
            state.qty.pop(sym, None)
            state.last_price.pop(sym, None)
        else:
            state.qty[sym] = new_q
            state.last_price[sym] = px
    equity -= costs
    state.equity = equity
    state.last_day = day

    pos = {s: (q, state.last_price[s]) for s, q in state.qty.items()}
    gross = sum(abs(q * p) for q, p in pos.values()) / equity if equity > 0 else 0.0
    net = sum(q * p for q, p in pos.values()) / equity if equity > 0 else 0.0
    return DayResult(day, eq0, price_pnl, funding_pnl, costs, equity, gross, net, trades, pos, target,
                     refreshed, notes)
