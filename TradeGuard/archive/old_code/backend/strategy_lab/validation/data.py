"""Read only the declared interval and fixed warmup from existing caches."""
import hashlib
from datetime import timedelta
from pathlib import Path
import polars as pl
from backend.market.models import Candle, utc_datetime
from ..models import MINUTES
from ..series import SeriesCache
from .protocol import RANGES, PROTOCOL

CACHES = (Path('data/strategy_lab/train_9b/candles'),
          Path('data/shadow_research/validation_period2/candles'))


def load_period(period):
    start, end = map(utc_datetime, RANGES[period])
    candles, coverage, fingerprint = {}, {}, hashlib.sha256()
    for tf, minutes in MINUTES.items():
        step = timedelta(minutes=minutes)
        begin = utc_datetime(int(start.timestamp())//(minutes*60)*(minutes*60)*1000)-step*PROTOCOL['warmup_bars']
        found = {}
        for cache in CACHES:
            path = cache/'symbol=ADAUSDT'/f'interval={minutes}.parquet'
            if not path.exists():
                continue
            frame = pl.scan_parquet(path).filter((pl.col('timestamp') >= begin) &
                (pl.col('timestamp')+pl.duration(minutes=minutes) <= end)).collect()
            for row in frame.to_dicts():
                c = Candle.model_validate(row)
                if c.timestamp in found and c != found[c.timestamp]:
                    raise ValueError(f'Conflicting duplicate {tf} {c.timestamp}')
                found[c.timestamp] = c
        values = [found[k] for k in sorted(found)]
        if not values or values[0].timestamp != begin or values[-1].timestamp+step <= end-step:
            raise ValueError(f'Incomplete {period} {tf} range')
        if any(not c.confirmed for c in values):
            raise ValueError('Unconfirmed historical bar')
        if any(b.timestamp-a.timestamp != step for a, b in zip(values, values[1:])):
            raise ValueError('Historical gap')
        for c in values:
            fingerprint.update(c.model_dump_json().encode())
        candles[tf] = values
        coverage[tf] = dict(first_open=values[0].timestamp.isoformat(), last_close=(values[-1].timestamp+step).isoformat(),
                            bars=len(values), coverage_percent=100, largest_gap_seconds=0, warmup_bars=250)
    return candles, dict(start=start.isoformat(), end=end.isoformat(), coverage=coverage, data_sha256=fingerprint.hexdigest())
