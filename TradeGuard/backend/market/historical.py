"""Paged historical OHLCV downloads with safe resume semantics."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

from .models import Candle
from .rest import BybitRESTClient
from .storage import ParquetCandleStore


def _as_utc(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def download_historical(
    symbols: Iterable[str], intervals: Iterable[str], *, store: ParquetCandleStore,
    start: datetime | str | None = None, end: datetime | str | None = None,
    days: int | None = None, client: BybitRESTClient | None = None,
) -> int:
    """Download all candles in a range, paging backwards from ``end``.

    Existing Parquet files are retained and merged by the store, so rerunning
    the same request is idempotent and can safely resume after interruption.
    """
    start_dt, end_dt = _as_utc(start), _as_utc(end) or datetime.now(timezone.utc)
    if days is not None and start_dt is not None:
        raise ValueError("Use start or days, not both")
    if start_dt is None and days is None:
        raise ValueError("Provide start or days")
    intervals = tuple(intervals)
    if days is not None:
        if days < 1:
            raise ValueError("days must be at least 1")
        start_dt = end_dt - timedelta(days=days)
    if start_dt and start_dt > end_dt:
        raise ValueError("start must be before end")
    own_client = client is None
    active_client = client or BybitRESTClient()
    total = 0
    if own_client:
        await active_client.__aenter__()
    try:
        for symbol in symbols:
            for interval in intervals:
                cursor_end = int(end_dt.timestamp() * 1000)
                while True:
                    page = await active_client.get_klines(symbol, interval, limit=1000, end=cursor_end)
                    if not page:
                        break
                    raw_oldest = min(c.timestamp for c in page)
                    if int(raw_oldest.timestamp() * 1000) > cursor_end:
                        raise RuntimeError("Historical pagination made no progress")
                    if start_dt:
                        page = [c for c in page if c.timestamp >= start_dt]
                    if end_dt:
                        page = [c for c in page if c.timestamp <= end_dt]
                    if page:
                        # REST has no confirmation flag; mark the current bar provisional.
                        if str(interval).isdigit():
                            now = datetime.now(timezone.utc).timestamp()
                            page = [c.model_copy(update={"confirmed": c.timestamp.timestamp() + int(interval) * 60 <= now}) for c in page]
                        store.write(page)
                        total += len(page)
                    if start_dt and raw_oldest <= start_dt:
                        break
                    next_end = int(raw_oldest.timestamp() * 1000) - 1
                    if next_end >= cursor_end:
                        break
                    cursor_end = next_end
    finally:
        if own_client:
            await active_client.__aexit__(None, None, None)
    return total

