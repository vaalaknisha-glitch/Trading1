"""Загрузка истории для проверки ИИ сканера (20.10.2026): 1d всех USDT-перпетуалов, затем 1m и funding по составу.

Источник: S3-зеркало data.binance.vision (тот же архив). Проверка sha256 по .CHECKSUM, повторный запуск докачивает.
  python scanner_hist_download.py daily  <root> [--from 2024-11 --to 2026-09]
  python scanner_hist_download.py minute <root> <universe.csv>
Сырые zip не хранятся: 1d -> <root>/klines_1d/SYM.csv.gz; 1m -> <root>/m1/SYM/SYM-YYYY-MM.npy (float64: t_sec,o,h,l,c,vol,count,taker_buy_vol);
funding -> <root>/funding/SYM.csv.gz.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from download_binance_archive import BUCKET, http_get, list_bucket, parse_zip_csv, KLINE_RAW  # noqa: E402
import hashlib  # noqa: E402


def get_checked(key: str) -> bytes | None:
    data = http_get(f"{BUCKET}/{key}")
    if data is None:
        return None
    chk = http_get(f"{BUCKET}/{key}.CHECKSUM")
    if chk is not None and hashlib.sha256(data).hexdigest() != chk.decode().split()[0].lower():
        raise ValueError(f"CHECKSUM {key}")
    return data


def months(a: str, b: str) -> list[str]:
    return [str(m) for m in pd.period_range(a, b, freq="M")]


def daily(root: Path, start: str, end: str) -> None:
    dirs, _ = list_bucket("data/futures/um/monthly/klines/")
    syms = sorted({d.rstrip("/").split("/")[-1] for d in dirs})
    syms = [s for s in syms if s.endswith("USDT") and re.fullmatch(r"[0-9A-Z]+", s)]
    print("символов", len(syms), flush=True)
    out = root / "klines_1d"
    out.mkdir(parents=True, exist_ok=True)

    def one(sym: str) -> str:
        p = out / f"{sym}.csv.gz"
        if p.exists():
            return "skip"
        rows = []
        for m in months(start, end):
            data = get_checked(f"data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{m}.zip")
            if data:
                rows += parse_zip_csv(data, KLINE_RAW)
        with gzip.open(p.with_suffix(".tmp"), "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["open_time", "quote_volume"])
            seen = {int(r["open_time"]): r["quote_volume"] for r in rows}
            for k in sorted(seen):
                w.writerow([k, seen[k]])
        os.replace(p.with_suffix(".tmp"), p)
        return str(len(rows))

    with ThreadPoolExecutor(24) as ex:
        for i, r in enumerate(ex.map(one, syms), 1):
            if i % 50 == 0:
                print(i, r, flush=True)


def minute(root: Path, uni_path: str) -> None:
    uni = pd.read_csv(uni_path)
    jobs = set()
    for sym, g in uni.groupby("sym"):
        for m in g.month:
            p = pd.Period(m, "M")
            # месяц до — прогрев индикаторов; месяц после — удержание сделок с конца месяца
            for q in (p - 1, p, p + 1):
                if str(q) <= "2026-09":
                    jobs.add((sym, str(q)))
    jobs = sorted(jobs)
    print("файлов 1m:", len(jobs), flush=True)

    def one(job):
        sym, m = job
        p = root / "m1" / sym / f"{sym}-{m}.npy"
        if p.exists() or p.with_suffix(".none").exists():
            return 0
        p.parent.mkdir(parents=True, exist_ok=True)
        data = get_checked(f"data/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip")
        if data is None:
            p.with_suffix(".none").write_text("")
            return 0
        import zipfile
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            raw = z.read(z.namelist()[0])
        d = pd.read_csv(io.BytesIO(raw), header=None)
        if not str(d.iloc[0, 0]).strip().isdigit():
            d = d.iloc[1:]
        d = d.iloc[:, [0, 1, 2, 3, 4, 5, 8, 9]].astype(float).to_numpy()
        d[:, 0] = d[:, 0] // 1000
        d = d[np.unique(d[:, 0], return_index=True)[1]]
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, d)
        os.replace(tmp, p)
        return 1

    with ThreadPoolExecutor(16) as ex:
        for i, _ in enumerate(ex.map(one, jobs), 1):
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    # funding
    fd = root / "funding"
    fd.mkdir(exist_ok=True)

    def fund(sym):
        p = fd / f"{sym}.csv.gz"
        if p.exists():
            return
        rows = []
        for m in months("2024-12", "2026-09"):
            data = get_checked(f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
            if data:
                rows += parse_zip_csv(data, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        with gzip.open(p.with_suffix(".tmp"), "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["calc_time", "funding_rate"])
            for r in rows:
                w.writerow([r["calc_time"], r.get("last_funding_rate", r.get("funding_rate"))])
        os.replace(p.with_suffix(".tmp"), p)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fund, sorted(uni.sym.unique())))
    print("готово", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("root")
    ap.add_argument("uni", nargs="?")
    ap.add_argument("--from", dest="start", default="2024-11")
    ap.add_argument("--to", dest="end", default="2026-09")
    a = ap.parse_args()
    root = Path(a.root)
    if a.mode == "daily":
        daily(root, a.start, a.end)
    else:
        minute(root, a.uni)


if __name__ == "__main__":
    main()
