"""Открытый интерес, соотношения лонгов/шортов (metrics, шаг 5 мин) и 5m свечи из архива Binance.

Для проверки идеи «добавить в модель входа данные, которых нет в свечах» (19.10.2026).
Запуск: python download_oi_metrics.py --symbols a.txt --out oi_data [--start 2023-01-01 --end 2026-09-30]
Сохраняет <out>/<SYM>.csv.gz: 5m свеча + metrics на конец свечи. Докачивает недостающее.
Только стандартная библиотека Python.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import io
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
MET = ["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
       "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
COLS = ["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"] + MET


def get(url: str) -> bytes | None:
    delay = 2.0
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(delay)
        delay *= 2
    return None


def rows(data: bytes | None) -> list[list[str]]:
    if not data:
        return []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read(z.namelist()[0]).decode()
    out = list(csv.reader(io.StringIO(text)))
    return [r for r in out if r and r[0][:1].isdigit()]


def ts(s: str) -> int:
    """Время metrics ('2026-10-01 00:30:00', UTC) -> мс."""
    return int(dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def job(sym: str, out: Path, start: dt.date, end: dt.date, pool: ThreadPoolExecutor) -> str:
    path = out / f"{sym}.csv.gz"
    if path.exists():
        return f"{sym}: уже есть"
    months, d = [], start.replace(day=1)
    while d <= end:
        months.append(d)
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    days = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
    kl = pool.map(lambda m: rows(get(f"{BUCKET}/data/futures/um/monthly/klines/{sym}/5m/{sym}-5m-{m:%Y-%m}.zip")), months)
    me = pool.map(lambda x: rows(get(f"{BUCKET}/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{x:%Y-%m-%d}.zip")), days)
    candles = {}
    for part in kl:
        for r in part:
            candles[int(r[0])] = [r[0], r[1], r[2], r[3], r[4], r[7], r[10]]
    metrics = {}
    for part in me:
        for r in part:
            # Снимок metrics на момент t описывает рынок к концу 5m свечи, открытой в t-5 мин.
            metrics[ts(r[0]) - 300_000] = r[2:8]
    if not candles:
        return f"{sym}: нет свечей"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for t in sorted(candles):
            w.writerow(candles[t] + metrics.get(t, [""] * 6))
    os.replace(tmp, path)
    return f"{sym}: свечей {len(candles)}, metrics {len(metrics)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--out", default="oi_data")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    syms = [s.strip() for s in Path(a.symbols).read_text().split() if s.strip()]
    with ThreadPoolExecutor(a.workers) as pool:
        for s in syms:
            print(job(s, out, start, end, pool), flush=True)


if __name__ == "__main__":
    main()
