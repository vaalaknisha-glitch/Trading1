"""One 5-minute cycle: refresh bars -> close due trades -> find candidates -> features -> RULE + AI -> virtual trades."""
from __future__ import annotations

import logging
import math
import time

import numpy as np

from .config import BotConfig
BAR_MS = 300_000
from .features import FEATURES, book_depth, compute, quick_trigger
from .ledger import Ledger

log = logging.getLogger("capitulation")
RULE, AI = "RULE", "AI"


class Bot:
    def __init__(self, cfg: BotConfig, client, ledger: Ledger, model_bundle: dict | None):
        self.cfg, self.client, self.ledger = cfg, client, ledger
        self.model = model_bundle
        if model_bundle is not None and list(model_bundle["features"]) != FEATURES:
            raise ValueError("model feature list differs from features.FEATURES")
        self.bars: dict[str, np.ndarray] = {}
        self.last_cand: dict[str, int] = ledger.meta("last_candidate_bar", {}) or {}
        # The rule has its own cooldown counted from real dumps (as in the research), so a -3% candidate an
        # hour before does not hide the -5% bar that follows minutes later.
        self.last_dump: dict[str, int] = ledger.meta("last_dump_bar", {}) or {}

    # ------------------------------------------------------------------ data
    def warmup(self, now_ms: int) -> None:
        res = self.client.map(lambda s: (s, self.client.history(s, self.cfg.history_bars, now_ms)), self.cfg.symbols)
        self.bars = {s: a for s, a in res if len(a)}
        log.info("warmup: %d symbols", len(self.bars))

    def refresh(self, now_ms: int) -> None:
        def one(s):
            try:
                new = self.client.klines(s, limit=6, now_ms=now_ms)
            except Exception as e:  # keep old bars, symbol simply not up to date this cycle
                log.warning("klines %s: %s", s, e); return s, None
            return s, new
        for s, new in self.client.map(one, self.cfg.symbols):
            if new is None or len(new) == 0:
                continue
            old = self.bars.get(s)
            if old is None or len(old) == 0 or new[0, 0] - old[-1, 0] > BAR_MS:     # gap -> reload history
                try:
                    self.bars[s] = self.client.history(s, self.cfg.history_bars, now_ms)
                except Exception as e:
                    log.warning("history %s: %s", s, e)
                continue
            merged = np.concatenate([old[old[:, 0] < new[0, 0]], new])
            self.bars[s] = merged[-self.cfg.history_bars:]

    # ------------------------------------------------------------------ helpers
    def _aligned_btc(self, ts: np.ndarray) -> np.ndarray:
        b = self.bars.get("BTCUSDT")
        out = np.full(len(ts), np.nan)
        if b is None:
            return out
        idx = {int(t): i for i, t in enumerate(b[:, 0])}
        for j, t in enumerate(ts):
            i = idx.get(int(t))
            if i is not None:
                out[j] = b[i, 4]
        return out

    @staticmethod
    def _aligned_metrics(ts: np.ndarray, metrics: dict[int, dict[str, float]]) -> dict[str, np.ndarray]:
        m = {k: np.full(len(ts), np.nan) for k in ("oi", "oi_value", "ls_acc", "top_pos", "taker_ratio")}
        pos = {int(t): j for j, t in enumerate(ts)}
        for t, vals in metrics.items():
            j = pos.get(int(t))
            if j is not None:
                for k, v in vals.items():
                    m[k][j] = v
        # Binance publishes some 5m stats (taker ratio) one bar late: carry the last known value
        # forward for at most 2 bars so 1h windows are not wiped out by a single missing point.
        for a in m.values():
            for j in range(max(1, len(a) - 2), len(a)):
                if not np.isfinite(a[j]) and np.isfinite(a[j - 1]):
                    a[j] = a[j - 1]
        return m

    def _cost(self) -> float:
        return self.cfg.fee + self.cfg.extra_slippage

    # ------------------------------------------------------------------ trading
    def close_due(self, now_ms: int) -> int:
        n = 0
        for t in self.ledger.open_trades():
            if t["due_ms"] > now_ms:
                continue
            try:
                bid, ask = self.client.book_ticker(t["symbol"])
            except Exception as e:
                log.warning("bookTicker %s: %s", t["symbol"], e); continue
            c = self._cost()
            exit_eff = bid * (1 - c) if t["side"] > 0 else ask * (1 + c)
            ret = t["side"] * (exit_eff - t["entry"]) / t["entry"]
            late = now_ms - t["due_ms"] > 10 * 60_000
            self.ledger.close_trade(t["id"], now_ms, exit_eff, ret, ret * t["notional"],
                                    "LATE" if late else "OK")
            n += 1
        return n

    def evaluate(self, symbol: str, now_ms: int, book=None) -> dict | None:
        """Full feature vector + verdicts for one candidate (network: depth, metrics, funding).
        `book` = (bids, asks) fetched beforehand; None -> fetch now."""
        a = self.bars[symbol]
        ts = a[:, 0]
        k = dict(close=a[:, 4], qvol=a[:, 6], trades=a[:, 7], taker_buy_q=a[:, 8])
        bids, asks = book if book is not None else self.client.depth(symbol)
        bm1, bp1 = book_depth(bids, asks, 0.01)
        bm5, bp5 = book_depth(bids, asks, 0.05)
        metrics = self.client.metrics(symbol)
        funding = self.client.funding(symbol)
        f = compute(k, self._aligned_metrics(ts, metrics), self._aligned_btc(ts), funding,
                    dict(bp1=bp1, bm1=bm1, bp5=bp5, bm5=bm5))
        rule = (np.isfinite(f["r1h"]) and f["r1h"] <= self.cfg.dump_threshold
                and np.isfinite(f["book_thin_1"]) and f["book_thin_1"] <= self.cfg.book_thin_threshold)
        pred, side = math.nan, 0
        if self.model is not None:
            x = np.array([[f[n] for n in FEATURES]], dtype=float)
            pred = float(self.model["model"].predict(x)[0])
            hurdle = self.cfg.ai_k * self.cfg.model_cost(symbol)
            side = 1 if pred > hurdle else (-1 if pred < -hurdle else 0)
        last_ts = {}
        for t, vals in metrics.items():
            for kk in vals:
                last_ts[kk] = max(last_ts.get(kk, 0), t)
        diag = dict(bars=len(a), metric_lag_bars={kk: int((ts[-1] - v) // BAR_MS) for kk, v in last_ts.items()},
                    nan=[n for n in FEATURES if not np.isfinite(f[n])])
        if diag["nan"]:
            log.info("%s missing features %s; metric lag (bars) %s; bars %d", symbol, diag["nan"], diag["metric_lag_bars"], len(a))
        return dict(symbol=symbol, bar_ms=int(ts[-1]), f=f, diag=diag, rule=rule, pred=pred, side=side,
                    best_bid=float(bids[0, 0]) if len(bids) else math.nan,
                    best_ask=float(asks[0, 0]) if len(asks) else math.nan)

    def _try_open(self, brain: str, ev: dict, side: int, now_ms: int, signal_id) -> str:
        cfg = self.cfg
        cap, size, mx = ((cfg.rule_capital, cfg.rule_size, cfg.rule_max_open) if brain == RULE
                         else (cfg.ai_capital, cfg.ai_size, cfg.ai_max_open))
        open_ = self.ledger.open_trades(brain)
        if any(t["symbol"] == ev["symbol"] for t in open_):
            return "SKIP_ALREADY_OPEN"
        if len(open_) >= mx:
            return "SKIP_MAX_OPEN"
        px = ev["best_ask"] if side > 0 else ev["best_bid"]
        if not np.isfinite(px) or px <= 0:
            return "SKIP_NO_PRICE"
        c = self._cost()
        entry = px * (1 + c) if side > 0 else px * (1 - c)
        notional = size * self.ledger.equity(brain, cap)
        self.ledger.open_trade(brain, ev["symbol"], side, signal_id, now_ms, entry, notional,
                               now_ms + cfg.hold_seconds * 1000)
        return "OPEN_LONG" if side > 0 else "OPEN_SHORT"

    def cycle(self, now_ms: int) -> dict:
        t0 = time.time()
        expected = (now_ms // BAR_MS - 1) * BAR_MS          # open time of the last CLOSED bar
        self.refresh(now_ms)
        closed = self.close_due(now_ms)
        cands, gates = [], {}
        for s, a in self.bars.items():
            if len(a) == 0 or int(a[-1, 0]) != expected:
                continue
            r1h, vr = quick_trigger(a[:, 4], a[:, 6])
            hit = (np.isfinite(r1h) and abs(r1h) >= self.cfg.cand_move) or (np.isfinite(vr) and vr >= self.cfg.cand_vol_ratio)
            ai_ok = hit and expected - self.last_cand.get(s, -10**15) >= self.cfg.cooldown_bars * BAR_MS
            rule_ok = (np.isfinite(r1h) and r1h <= self.cfg.dump_threshold
                       and expected - self.last_dump.get(s, -10**15) >= self.cfg.cooldown_bars * BAR_MS)
            dump = np.isfinite(r1h) and r1h <= self.cfg.dump_threshold
            if ai_ok or rule_ok:
                cands.append(s); gates[s] = (ai_ok, rule_ok, hit, dump)
        # The rule needs entry in the first minutes: rule candidates go first, their books fetched in parallel.
        cands.sort(key=lambda s: not gates[s][1])
        def book(s):
            try:
                return s, self.client.depth(s)
            except Exception as e:
                log.warning("depth %s: %s", s, e); return s, None
        books = dict(self.client.map(book, [s for s in cands if gates[s][1]]))
        ok = sum(1 for a in self.bars.values() if len(a) and int(a[-1, 0]) == expected)
        results = []
        for s in cands:
            try:
                ev = self.evaluate(s, now_ms, books.get(s))
            except Exception as e:
                log.warning("evaluate %s: %s", s, e); continue
            ai_ok, rule_ok, hit, dump = gates[s]
            if ai_ok: self.last_cand[s] = expected
            if rule_ok: self.last_dump[s] = expected
            rule_action = (self._try_open(RULE, ev, 1, now_ms, None) if ev["rule"] else "NO_SIGNAL") if rule_ok else ("SKIP_COOLDOWN" if dump else "NO_SIGNAL")
            ai_action = (self._try_open(AI, ev, ev["side"], now_ms, None) if ev["side"] else "NO_SIGNAL") if ai_ok else ("SKIP_COOLDOWN" if hit else "NO_SIGNAL")
            sid = self.ledger.add_signal(ev["bar_ms"], s, dict(ev["f"], _diag=ev["diag"]), ev["rule"], ev["pred"], ev["side"], rule_action, ai_action)
            if sid:   # link the trades just opened to their signal
                with self.ledger.db:
                    self.ledger.db.execute("UPDATE trades SET signal_id=? WHERE signal_id IS NULL AND symbol=? AND opened_ms=?",
                                           (sid, s, now_ms))
            results.append((s, rule_action, ai_action))
            log.info("%s r1h=%.3f thin=%.4f rule=%s pred=%.4f -> RULE %s, AI %s", s, ev["f"]["r1h"],
                     ev["f"]["book_thin_1"], ev["rule"], ev["pred"], rule_action, ai_action)
        self.ledger.set_meta("last_candidate_bar", self.last_cand)
        self.ledger.set_meta("last_dump_bar", self.last_dump)
        secs = time.time() - t0
        self.ledger.log_cycle(now_ms, expected, ok, len(cands), secs)
        return dict(bar=expected, symbols_ok=ok, candidates=cands, results=results, closed=closed, seconds=secs)
