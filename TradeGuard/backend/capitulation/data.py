"""Binance USD-M public REST (no API keys). Thread-safe, retrying, rate-friendly."""
from __future__ import annotations

import concurrent.futures as cf
import math
import threading
import time

import httpx
import numpy as np

BASE = "https://fapi.binance.com"
BAR_MS = 300_000


class BinanceClient:
    def __init__(self, timeout: float = 15.0, retries: int = 3, workers: int = 8, transport=None) -> None:
        self.http = httpx.Client(base_url=BASE, timeout=timeout, transport=transport,
                                 headers={"User-Agent": "TradeGuard-capitulation/1.0"})
        self.retries = retries
        self.pool = cf.ThreadPoolExecutor(workers)
        self._lock = threading.Lock()
        self.weight_used = 0

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        self.http.close()

    def get(self, path: str, **params):
        err = None
        for k in range(self.retries + 1):
            try:
                r = self.http.get(path, params=params)
                w = r.headers.get("x-mbx-used-weight-1m")
                if w:
                    with self._lock:
                        self.weight_used = int(w)
                if r.status_code == 418:                   # IP ban (shared with the scanner) -> no retry, next cycle tries again
                    raise RuntimeError(f"Binance {path} {params}: IP banned 418, Retry-After {r.headers.get('Retry-After')}")
                if r.status_code == 429:                   # rate limited -> wait at least Retry-After (max 120 s)
                    try:
                        ra = float(r.headers.get("Retry-After") or 0)
                    except ValueError:
                        ra = 0.0
                    time.sleep(min(120, max(ra, 5 * 2 ** k))); err = RuntimeError("rate limited 429"); continue
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError) as e:
                err = e
                time.sleep(1.0 * 2 ** k)
        raise RuntimeError(f"Binance {path} {params}: {err}")

    def map(self, fn, items):
        return list(self.pool.map(fn, items))

    # ------------------------------------------------------------------ endpoints
    def klines(self, symbol: str, limit: int = 3, end_ms: int | None = None, now_ms: int | None = None) -> np.ndarray:
        """Closed 5m bars as array [open_ms, open, high, low, close, volume, quote_vol, trades, taker_buy_quote]."""
        return self._klines(symbol, limit, end_ms, now_ms)[0]

    def _klines(self, symbol, limit, end_ms, now_ms):
        p = dict(symbol=symbol, interval="5m", limit=limit)
        if end_ms is not None:
            p["endTime"] = end_ms
        rows = self.get("/fapi/v1/klines", **p)
        now_ms = now_ms or int(time.time() * 1000)
        out = [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7]),
                float(r[8]), float(r[10])] for r in rows if int(r[6]) < now_ms]      # drop the bar still forming
        return np.array(out, dtype=float).reshape(-1, 9), len(rows)

    def history(self, symbol: str, bars: int, now_ms: int | None = None) -> np.ndarray:
        parts, end = [], None
        while sum(len(p) for p in parts) < bars:
            a, nraw = self._klines(symbol, 1500, end, now_ms)
            if len(a) == 0:
                break
            parts.insert(0, a)
            end = int(a[0, 0]) - 1
            if nraw < 1500:          # exchange has no older bars (the dropped forming bar does not count)
                break
        a = np.concatenate(parts) if parts else np.zeros((0, 9))
        _, idx = np.unique(a[:, 0], return_index=True)
        return a[idx][-bars:]

    def depth(self, symbol: str) -> tuple[np.ndarray, np.ndarray]:
        d = self.get("/fapi/v1/depth", symbol=symbol, limit=1000)
        bids = np.array([[float(p), float(q)] for p, q in d["bids"]]).reshape(-1, 2)
        asks = np.array([[float(p), float(q)] for p, q in d["asks"]]).reshape(-1, 2)
        return bids, asks

    def book_ticker(self, symbol: str) -> tuple[float, float]:
        d = self.get("/fapi/v1/ticker/bookTicker", symbol=symbol)
        return float(d["bidPrice"]), float(d["askPrice"])

    def funding(self, symbol: str) -> float:
        d = self.get("/fapi/v1/premiumIndex", symbol=symbol)
        try:
            return float(d["lastFundingRate"])
        except (KeyError, TypeError, ValueError):
            return math.nan

    def metrics(self, symbol: str, bars: int = 301) -> dict[int, dict[str, float]]:
        """bar_open_ms -> {oi, oi_value, ls_acc, top_pos, taker_ratio}; timestamps floored to the 5m bar
        (same alignment as the research archive)."""
        out: dict[int, dict[str, float]] = {}

        def put(rows, field_map):
            for r in rows or []:
                ts = int(r["timestamp"]) // BAR_MS * BAR_MS
                d = out.setdefault(ts, {})
                for src, dst in field_map.items():
                    try:
                        d[dst] = float(r[src])
                    except (KeyError, TypeError, ValueError):
                        pass
        put(self.get("/futures/data/openInterestHist", symbol=symbol, period="5m", limit=500),
            {"sumOpenInterest": "oi", "sumOpenInterestValue": "oi_value"})
        put(self.get("/futures/data/globalLongShortAccountRatio", symbol=symbol, period="5m", limit=60),
            {"longShortRatio": "ls_acc"})
        put(self.get("/futures/data/topLongShortPositionRatio", symbol=symbol, period="5m", limit=60),
            {"longShortRatio": "top_pos"})
        put(self.get("/futures/data/takerlongshortRatio", symbol=symbol, period="5m", limit=60),
            {"buySellRatio": "taker_ratio"})
        return out
