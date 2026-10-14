"""Market data for the rotation strategy.

live:   public Bybit v5 REST (no keys) through the shared BybitRESTClient / rate limiter.
replay: research CSV files from C:\\Trading\\_research\\csv (1h klines + funding).
"""
from __future__ import annotations

import asyncio
import csv
import gzip
from pathlib import Path

import numpy as np

from .config import RotationConfig
from .engine import DAY_MS, MarketData


def _base(symbol: str) -> str:
    return symbol[:-4] if symbol.endswith("USDT") else symbol


def _excluded(symbol: str, cfg: RotationConfig) -> bool:
    b = _base(symbol)
    return b in cfg.excluded_bases or b.lstrip("0123456789") in cfg.excluded_bases


TRADFI_SINCE_DAY = 20393          # 2025-11-01: Bybit/Binance start listing stock/commodity perpetuals
TRADFI_WEEKEND_RATIO = 0.55        # research FINDINGS §13: crypto >= 0.55, stocks/ETF/commodities <= 0.53


def looks_tradfi(days: np.ndarray, turnover: np.ndarray, launch_day: int) -> bool:
    """Stock/ETF/commodity perpetual: its weekend turnover collapses, crypto's does not."""
    if launch_day < TRADFI_SINCE_DAY:
        return False
    ok = np.isfinite(turnover) & (turnover > 0)
    weekend = ((days + 3) % 7) >= 5          # day 0 (1970-01-01) was a Thursday
    we, wd = turnover[ok & weekend], turnover[ok & ~weekend]
    if we.size < 2 or wd.size < 5:
        return False
    return float(np.median(we)) < TRADFI_WEEKEND_RATIO * float(np.median(wd))


# ----------------------------------------------------------------------------- live
async def _instruments(client) -> dict[str, dict]:
    out: dict[str, dict] = {}
    cursor, seen = None, set()
    while True:
        params = dict(category="linear", settleCoin="USDT", limit=1000)
        if cursor:
            params["cursor"] = cursor
        page = await client.request("/v5/market/instruments-info", params)
        for r in page.get("list", []):
            out[r["symbol"]] = r
        cursor = page.get("nextPageCursor") or None
        if not cursor or cursor in seen:
            break
        seen.add(cursor)
    return out


async def _daily_klines(client, symbol: str, first_day: int, last_day: int) -> dict[int, tuple[float, float]]:
    """day -> (close, turnover) for complete UTC days in [first_day, last_day]."""
    rows: dict[int, tuple[float, float]] = {}
    end = (last_day + 1) * DAY_MS - 1
    start = first_day * DAY_MS
    while end >= start:
        page = await client.request("/v5/market/kline", dict(category="linear", symbol=symbol, interval="D",
                                                             start=start, end=end, limit=1000))
        lst = page.get("list", [])
        if not lst:
            break
        for k in lst:
            d = int(k[0]) // DAY_MS
            if first_day <= d <= last_day:
                rows[d] = (float(k[4]), float(k[6]) if len(k) > 6 else 0.0)
        oldest = min(int(k[0]) for k in lst)
        if len(lst) < 1000:
            break
        end = oldest - 1
    return rows


async def _funding(client, symbol: str, first_day: int, last_day: int) -> list[tuple[int, float]]:
    out: dict[int, float] = {}
    start, end = first_day * DAY_MS, (last_day + 1) * DAY_MS
    while end > start:
        page = await client.request("/v5/market/funding/history",
                                    dict(category="linear", symbol=symbol, startTime=start, endTime=end, limit=200))
        lst = page.get("list", [])
        for r in lst:
            out[int(r["fundingRateTimestamp"])] = float(r["fundingRate"])
        if len(lst) < 200:
            break
        end = min(int(r["fundingRateTimestamp"]) for r in lst) - 1
    return sorted(out.items())


async def fetch_live(cfg: RotationConfig, first_day: int, last_day: int, held: set[str], *,
                     funding_from: int | None = None, client=None):
    """Return (MarketData, observed last prices, info dict)."""
    own = client is None
    if own:
        from backend.market.rest import BybitRESTClient
        client = BybitRESTClient()
        await client.__aenter__()
    try:
        inst = await _instruments(client)
        tickers = (await client.request("/v5/market/tickers", dict(category="linear")))["list"]
        observed = {r["symbol"]: float(r["lastPrice"]) for r in tickers if r.get("lastPrice")}
        trading = {s for s, r in inst.items() if r.get("status") == "Trading" and r.get("contractType") == "LinearPerpetual"
                   and r.get("quoteCoin") == "USDT" and not _excluded(s, cfg)}
        ranked = sorted((r for r in tickers if r["symbol"] in trading),
                        key=lambda r: -float(r.get("turnover24h") or 0))
        candidates = [r["symbol"] for r in ranked[:cfg.universe_prefilter]]
        symbols = sorted(set(candidates) | held | {"BTCUSDT"})
        sem = asyncio.Semaphore(6)

        async def one(s):
            async with sem:
                return s, await _daily_klines(client, s, first_day, last_day)
        kl = dict(await asyncio.gather(*(one(s) for s in symbols)))
        days = np.arange(first_day, last_day + 1)
        closes = np.full((len(days), len(symbols)), np.nan)
        turn = np.full_like(closes, np.nan)
        for j, s in enumerate(symbols):
            for d, (c, tv) in kl[s].items():
                closes[d - first_day, j] = c
                turn[d - first_day, j] = tv
        avg_turn = np.nanmean(turn[-30:], axis=0) if len(days) else np.zeros(len(symbols))
        launch = []
        for j, s in enumerate(symbols):
            lt = int(inst.get(s, {}).get("launchTime") or 0)
            fv = np.flatnonzero(np.isfinite(closes[:, j]))
            first_seen = int(days[fv[0]]) if fv.size else last_day + 1
            launch.append(lt // DAY_MS if lt else first_seen)
        tradfi = [s for j, s in enumerate(symbols) if s in candidates and looks_tradfi(days, turn[:, j], launch[j])]
        cand_idx = [symbols.index(s) for s in candidates if s not in tradfi]
        top = sorted(cand_idx, key=lambda j: -np.nan_to_num(avg_turn[j]))[:cfg.universe_size]
        universe = np.zeros(len(symbols), bool)
        universe[top] = True
        fund_syms = [s for j, s in enumerate(symbols) if universe[j] or s in held]

        async def fone(s):
            async with sem:
                return s, await _funding(client, s, funding_from if funding_from is not None else last_day, last_day)
        funding = dict(await asyncio.gather(*(fone(s) for s in fund_syms)))
        md = MarketData(symbols, days, closes, universe, np.array(launch), funding)
        info = dict(universe=[symbols[j] for j in top], candidates=len(candidates), symbols=len(symbols),
                    tradfi_excluded=tradfi)
        return md, observed, info
    finally:
        if own:
            await client.__aexit__(None, None, None)


# ----------------------------------------------------------------------------- replay
def load_research_csv(csv_dir: Path, cfg: RotationConfig) -> MarketData:
    """Daily closes = close of the last 1h candle of each UTC day (as in the research backtest)."""
    files = sorted(csv_dir.glob("*_klines_1h.csv.gz"))
    data: dict[str, dict[int, float]] = {}
    funding: dict[str, list[tuple[int, float]]] = {}
    for f in files:
        sym = f.name.split("_")[0]
        if _excluded(sym, cfg):
            continue
        closes: dict[int, float] = {}
        with gzip.open(f, "rt", newline="") as fh:
            for r in csv.DictReader(fh):
                ts = int(r["timestamp"])
                if ts % DAY_MS == 23 * 3_600_000:
                    closes[ts // DAY_MS] = float(r["close"])
        data[sym] = closes
        fp = csv_dir / f"{sym}_funding.csv.gz"
        if fp.exists():
            with gzip.open(fp, "rt", newline="") as fh:
                funding[sym] = sorted((int(r["timestamp"]), float(r["funding_rate"])) for r in csv.DictReader(fh))
    symbols = sorted(data)
    first = min(min(v) for v in data.values() if v)
    last = max(max(v) for v in data.values() if v)
    days = np.arange(first, last + 1)
    closes = np.full((len(days), len(symbols)), np.nan)
    for j, s in enumerate(symbols):
        for d, c in data[s].items():
            closes[d - first, j] = c
    launch = np.array([min(data[s]) if data[s] else last + 1 for s in symbols])
    return MarketData(symbols, days, closes, np.ones(len(symbols), bool), launch, funding)
