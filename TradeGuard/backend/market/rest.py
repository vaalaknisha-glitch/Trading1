"""Async, rate-limit-aware client for Bybit's public v5 REST API."""
from __future__ import annotations

import asyncio
import random
from collections.abc import Mapping
from typing import Any

import httpx

from .logging import get_logger
from .models import Candle, Instrument
from .normalizer import normalize_instruments, normalize_klines

log = get_logger(__name__)


class BybitAPIError(RuntimeError):
    def __init__(self, ret_code: int, ret_msg: str) -> None:
        super().__init__(f"Bybit API error {ret_code}: {ret_msg}")
        self.ret_code = ret_code
        self.ret_msg = ret_msg


class AsyncRateLimiter:
    def __init__(self, min_interval: float = 0.05) -> None:
        self.min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = asyncio.get_running_loop().time()
            delay = self.min_interval - (now - self._last)
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = asyncio.get_running_loop().time()


class BybitRESTClient:
    def __init__(self, base_url: str = "https://api.bybit.com", *, timeout: float = 15,
                 max_retries: int = 3, rate_limit_interval: float = 0.05,
                 client: httpx.AsyncClient | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.rate_limiter = AsyncRateLimiter(rate_limit_interval)
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> "BybitRESTClient":
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_client and self._client:
            await self._client.aclose()

    async def request(self, endpoint: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if self._client is None:
            await self.__aenter__()
        assert self._client is not None
        for attempt in range(self.max_retries + 1):
            await self.rate_limiter.wait()
            try:
                response = await self._client.get(endpoint, params=dict(params))
                response.raise_for_status()
                body = response.json()
                if body.get("retCode", 0) == 0:
                    return body.get("result", {})
                error = BybitAPIError(int(body.get("retCode", -1)), str(body.get("retMsg", "unknown")))
                # 10006 is the public API rate-limit response.
                if error.ret_code != 10006 or attempt >= self.max_retries:
                    raise error
                delay = min(10.0, 0.5 * (2 ** attempt) + random.random() * 0.2)
                log.warning("bybit_rate_limited", attempt=attempt, delay=delay)
                await asyncio.sleep(delay)
            except (httpx.HTTPError, BybitAPIError) as exc:
                if isinstance(exc, BybitAPIError) and exc.ret_code != 10006:
                    raise
                if attempt >= self.max_retries:
                    raise
                delay = min(10.0, 0.5 * (2 ** attempt) + random.random() * 0.2)
                log.warning("bybit_request_retry", endpoint=endpoint, attempt=attempt, error=str(exc))
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def get_instruments(self, *, settle_coin: str = "USDT") -> list[Instrument]:
        result: list[Instrument] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {"category": "linear", "settleCoin": settle_coin, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = await self.request("/v5/market/instruments-info", params)
            result.extend(normalize_instruments(page.get("list", [])))
            cursor = page.get("nextPageCursor") or None
            if not cursor:
                break
        return [i for i in result if i.quote_coin == settle_coin.upper()
                and i.status.value == "Trading"
                and (i.contract_type is None or i.contract_type == "LinearPerpetual")]

    async def discover_active_instruments(self, *, settle_coin: str = "USDT") -> list[Instrument]:
        """Descriptive alias used by scanner code and integrations."""
        return await self.get_instruments(settle_coin=settle_coin)

    async def get_klines(self, symbol: str, interval: str = "15", *, limit: int = 1000,
                         start: int | None = None, end: int | None = None) -> list[Candle]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        params: dict[str, Any] = {"category": "linear", "symbol": symbol.upper(), "interval": interval,
                                  "limit": min(limit, 1000)}
        if start is not None: params["start"] = start
        if end is not None: params["end"] = end
        result = await self.request("/v5/market/kline", params)
        return normalize_klines(result.get("list", []), symbol=symbol, interval=interval)

    async def fetch_ohlcv(self, symbol: str, interval: str = "15", *, limit: int = 1000,
                          start: int | None = None, end: int | None = None) -> list[Candle]:
        return await self.get_klines(symbol, interval, limit=limit, start=start, end=end)
