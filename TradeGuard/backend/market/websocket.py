"""Reconnectable public Bybit WebSocket streams (no authentication)."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import websockets

from .logging import get_logger
from .models import Candle, Ticker
from .normalizer import normalize_kline, normalize_ticker

log = get_logger(__name__)


class BybitPublicWebSocket:
    def __init__(self, *, testnet: bool = False, reconnect_delay: float = 2.0,
                 ping_interval: float = 20.0) -> None:
        host = "stream-testnet.bybit.com" if testnet else "stream.bybit.com"
        self.url = f"wss://{host}/v5/public/linear"
        self.reconnect_delay = reconnect_delay
        self.ping_interval = ping_interval

    async def messages(self, topics: list[str]) -> AsyncIterator[dict[str, Any]]:
        """Yield raw topic messages forever, reconnecting on transient failures."""
        while True:
            try:
                async with websockets.connect(self.url, ping_interval=self.ping_interval,
                                              ping_timeout=self.ping_interval) as socket:
                    await socket.send(json.dumps({"op": "subscribe", "args": topics}))
                    async def heartbeat() -> None:
                        while True:
                            await asyncio.sleep(self.ping_interval)
                            await socket.send(json.dumps({"op": "ping"}))

                    heartbeat_task = asyncio.create_task(heartbeat())
                    try:
                        async for raw in socket:
                            message = json.loads(raw)
                            if message.get("op") in {"ping", "pong"}:
                                continue
                            if message.get("success") is False:
                                log.error("bybit_ws_subscription_error", message=message)
                            else:
                                yield message
                    finally:
                        heartbeat_task.cancel()
                        await asyncio.gather(heartbeat_task, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("bybit_ws_reconnect", error=str(exc), delay=self.reconnect_delay)
                await asyncio.sleep(self.reconnect_delay)

    async def tickers(self, symbols: list[str]) -> AsyncIterator[Ticker]:
        topics = [f"tickers.{s.upper()}" for s in symbols]
        async for message in self.messages(topics):
            if message.get("topic", "").startswith("tickers."):
                data = message.get("data") or {}
                if isinstance(data, dict):
                    yield normalize_ticker(data, timestamp=message.get("ts"))

    async def klines(self, symbol: str, interval: str = "15") -> AsyncIterator[Candle]:
        topic = f"kline.{interval}.{symbol.upper()}"
        async for message in self.messages([topic]):
            if message.get("topic") != topic:
                continue
            for row in message.get("data") or []:
                yield normalize_kline(row, symbol=symbol, interval=interval,
                                      confirmed=bool(row.get("confirm", False)) if isinstance(row, dict) else True)
