"""Local Parquet persistence for normalized candles."""
from __future__ import annotations

from pathlib import Path
import os
import re
import threading
from functools import wraps

_STORE_LOCK = threading.RLock()

def locked(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        with _STORE_LOCK:
            return fn(*args, **kwargs)
    return call
from typing import Iterable

import polars as pl

from .models import Candle


class ParquetCandleStore:
    def __init__(self, root: str | Path = "data/market") -> None:
        self.root = Path(root)

    def path_for(self, symbol: str, interval: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", symbol) or not re.fullmatch(r"[0-9DWM]+", interval):
            raise ValueError("Invalid symbol or interval")
        safe_symbol = symbol.upper()
        return self.root / f"symbol={safe_symbol}" / f"interval={interval}.parquet"

    @locked
    def write(self, candles: Iterable[Candle]) -> Path | None:
        values = list(candles)
        if not values:
            return None
        first = values[0]
        if any((c.symbol, c.interval) != (first.symbol, first.interval) for c in values):
            raise ValueError("Write one symbol and interval at a time")
        path = self.path_for(first.symbol, first.interval)
        path.parent.mkdir(parents=True, exist_ok=True)
        incoming = pl.DataFrame([c.model_dump() for c in values]).with_columns(
            pl.col("timestamp").cast(pl.Datetime("ms", "UTC"))
        )
        if path.exists():
            existing = pl.read_parquet(path)
            incoming = pl.concat([existing, incoming], how="diagonal_relaxed")
        incoming = incoming.unique(subset=["symbol", "interval", "timestamp"], keep="last").sort("timestamp")
        temporary = path.with_suffix(".parquet.tmp")
        incoming.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
        return path

    @locked
    def read(self, symbol: str, interval: str) -> pl.DataFrame:
        path = self.path_for(symbol, interval)
        if not path.exists():
            return pl.DataFrame()
        return pl.read_parquet(path).sort("timestamp")

