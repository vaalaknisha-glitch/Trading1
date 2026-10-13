"""Small orchestration helper for historical downloads and live persistence."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable

from .models import Candle
from .rest import BybitRESTClient
from .storage import ParquetCandleStore
from .websocket import BybitPublicWebSocket


async def download_history(symbols: Iterable[str], intervals: Iterable[str], *, store: ParquetCandleStore,
                           limit: int = 1000) -> None:
    async with BybitRESTClient() as client:
        for symbol in symbols:
            for interval in intervals:
                candles = await client.get_klines(symbol, interval, limit=limit)
                store.write(candles)


async def collect_klines(symbol: str, interval: str, *, store: ParquetCandleStore) -> None:
    stream = BybitPublicWebSocket()
    async for candle in stream.klines(symbol, interval):
        store.write([candle])


def run_klines(symbol: str, interval: str, store_path: str = "data/market") -> None:
    asyncio.run(collect_klines(symbol, interval, store=ParquetCandleStore(store_path)))

