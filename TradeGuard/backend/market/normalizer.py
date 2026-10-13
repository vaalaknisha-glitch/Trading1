"""Bybit v5 payload normalization."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .models import Candle, Instrument, InstrumentStatus, Ticker


def _decimal(value: Any) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def normalize_instrument(payload: dict[str, Any]) -> Instrument:
    lot = payload.get("lotSizeFilter") or {}
    price = payload.get("priceFilter") or {}
    return Instrument(
        symbol=str(payload["symbol"]).upper(),
        base_coin=payload.get("baseCoin"),
        quote_coin=str(payload.get("quoteCoin") or "USDT").upper(),
        settle_coin=payload.get("settleCoin"),
        status=payload.get("status", InstrumentStatus.TRADING),
        contract_type=payload.get("contractType"),
        tick_size=_decimal(price.get("tickSize")),
        qty_step=_decimal(lot.get("qtyStep")),
    )


def normalize_instruments(payload: list[dict[str, Any]]) -> list[Instrument]:
    return [normalize_instrument(item) for item in payload]


def normalize_kline(row: list[Any] | dict[str, Any], *, symbol: str, interval: str, confirmed: bool = True) -> Candle:
    if isinstance(row, dict):
        return Candle(symbol=symbol.upper(), interval=str(interval), timestamp=int(row["start"]),
                      open=float(row["open"]), high=float(row["high"]), low=float(row["low"]),
                      close=float(row["close"]), volume=float(row["volume"]),
                      turnover=float(row["turnover"]) if row.get("turnover") else None,
                      confirmed=bool(row.get("confirm", confirmed)))
    if len(row) < 6:
        raise ValueError("Bybit kline row must contain at least 6 values")
    return Candle(
        symbol=symbol.upper(), interval=str(interval), timestamp=int(row[0]),
        open=float(row[1]), high=float(row[2]), low=float(row[3]), close=float(row[4]),
        volume=float(row[5]), turnover=float(row[6]) if len(row) > 6 and row[6] not in (None, "") else None,
        confirmed=confirmed,
    )


def normalize_klines(rows: list[list[Any] | dict[str, Any]], *, symbol: str, interval: str) -> list[Candle]:
    # REST returns newest first; internal consumers always get chronological data.
    return sorted((normalize_kline(row, symbol=symbol, interval=interval) for row in rows), key=lambda c: c.timestamp)


def normalize_ticker(payload: dict[str, Any], *, timestamp: int | float | None = None) -> Ticker:
    ts = timestamp if timestamp is not None else datetime.now(tz=timezone.utc)
    return Ticker(
        symbol=str(payload["symbol"]).upper(), timestamp=ts,
        last_price=float(payload.get("lastPrice") or 0),
        bid_price=float(payload["bid1Price"]) if payload.get("bid1Price") else None,
        ask_price=float(payload["ask1Price"]) if payload.get("ask1Price") else None,
        mark_price=float(payload["markPrice"]) if payload.get("markPrice") else None,
        index_price=float(payload["indexPrice"]) if payload.get("indexPrice") else None,
        change_24h=float(payload["price24hPcnt"]) * 100 if payload.get("price24hPcnt") else None,
        volume_24h=float(payload["volume24h"]) if payload.get("volume24h") else None,
        turnover_24h=float(payload["turnover24h"]) if payload.get("turnover24h") else None,
    )
