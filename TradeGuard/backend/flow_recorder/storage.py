"""Atomic, idempotent daily Parquet parts. Only this recorder owns this directory."""
from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

KINDS = ('trades_1s', 'liquidations', 'book_1s', 'ticker_1s', 'coverage')
KEYS = {'liquidations': ['event_id'], 'coverage': ['event_id']}


def day_of(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime('%Y-%m-%d')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def merge(frames, kind):
    df = pl.concat(frames, how='diagonal_relaxed')
    return df.unique(subset=KEYS.get(kind, ['symbol', 'timestamp']), keep='last', maintain_order=True).sort('timestamp')


def atomic_parquet(path, frame):
    tmp = path.with_suffix('.tmp')
    frame.write_parquet(tmp, compression='zstd')
    with tmp.open('r+b') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.buffer = defaultdict(list)
        self.run_id = uuid.uuid4().hex
        self.sequence = 0
        self.last_flush_ms = None
        self.watermarks = {}
        self.persisted = defaultdict(dict)
        self.liquidation_ids = {}
        # Only recent partitions can overlap a restart. No full historical scan.
        for day in sorted(p for p in self.root.glob('????-??-??') if p.is_dir())[-2:]:
            for kind in ('trades_1s', 'liquidations', 'book_1s', 'ticker_1s'):
                for path in [*day.glob(f'{kind}.parquet'), *day.glob(f'{kind}.part-*.parquet')]:
                    df = pl.read_parquet(path)
                    if kind == 'liquidations':
                        self.liquidation_ids.update(zip(df['event_id'].to_list(), df['timestamp'].to_list()))
                    else:
                        for symbol, stamp in df.group_by('symbol').agg(pl.col('timestamp').max()).iter_rows():
                            self.persisted[kind][symbol] = max(stamp, self.persisted[kind].get(symbol, 0))
                            if kind == 'trades_1s':
                                self.watermarks[symbol] = max(stamp, self.watermarks.get(symbol, 0))

    def add(self, kind, row):
        if kind not in KINDS:
            raise ValueError(kind)
        if kind in ('trades_1s', 'book_1s', 'ticker_1s') and row['timestamp'] <= self.persisted[kind].get(row['symbol'], -1):
            return
        if kind == 'liquidations':
            if row['event_id'] in self.liquidation_ids:
                return
            self.liquidation_ids[row['event_id']] = row['timestamp']
        if kind == 'coverage' and row.get('end_timestamp') is not None:
            # Coverage intervals crossing midnight belong to both UTC partitions.
            boundary = (row['timestamp'] // 86400000 + 1) * 86400000
            if boundary < row['end_timestamp']:
                self.add(kind, dict(row, end_timestamp=boundary))
                self.add(kind, dict(row, timestamp=boundary, event_id=uuid.uuid4().hex))
                return
        self.buffer[(day_of(row['timestamp']), kind)].append(row)

    def flush(self):
        for (day, kind), rows in list(self.buffer.items()):
            if not rows:
                continue
            folder = self.root / day
            folder.mkdir(exist_ok=True)
            frame = merge([pl.DataFrame(rows, infer_schema_length=None)], kind)
            self.sequence += 1
            path = folder / f'{kind}.part-{self.run_id}-{self.sequence:08d}.parquet'
            atomic_parquet(path, frame)
            if kind in ('trades_1s', 'book_1s', 'ticker_1s'):
                for symbol, stamp in frame.group_by('symbol').agg(pl.col('timestamp').max()).iter_rows():
                    self.persisted[kind][symbol] = max(stamp, self.persisted[kind].get(symbol, -1))
            del self.buffer[(day, kind)]
        self.last_flush_ms = int(time.time() * 1000)
        cutoff = self.last_flush_ms - 2 * 86400000
        self.liquidation_ids = {key: ts for key, ts in self.liquidation_ids.items() if ts >= cutoff}

    def compact(self, before_day):
        for folder in sorted(self.root.glob('????-??-??')):
            if not folder.is_dir() or folder.name >= before_day:
                continue
            for kind in KINDS:
                parts = sorted(folder.glob(f'{kind}.part-*.parquet'))
                if not parts:
                    continue
                target = folder / f'{kind}.parquet'
                inputs = ([target] if target.exists() else []) + parts
                atomic_parquet(target, merge([pl.read_parquet(p) for p in inputs], kind))
                # A crash here is safe: the next merge removes identical keys.
                for path in parts:
                    path.unlink()


class ProcessLock:
    def __init__(self, root):
        self.path = Path(root) / 'recorder.lock'
        self.file = None

    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('a+b')
        self.file.seek(0)
        if self.path.stat().st_size == 0:
            self.file.write(b'0'); self.file.flush()
        self.file.seek(0)
        try:
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.file.close()
            raise RuntimeError('Flow Recorder already running') from None
        return self

    def __exit__(self, *_):
        import msvcrt
        self.file.seek(0)
        msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        self.file.close()
