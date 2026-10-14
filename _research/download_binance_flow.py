"""Download Binance USD-M futures FLOW history from the public archive https://data.binance.vision
(no API keys). Output: CSV.gz per symbol and month, ready for research.

  1m klines (incl. taker-buy volume, trade count)   data/futures/um/{monthly|daily}/klines/SYM/1m
  metrics: open interest, long/short ratios, taker buy/sell volume ratio, 5 min    .../daily/metrics/SYM
  bookDepth: order-book depth within +-1..5 % (kept: last snapshot per 5 min)   .../daily/bookDepth/SYM
  fundingRate                                                                      .../monthly/fundingRate/SYM

Usage (from C:\\Trading\\TradeGuard):
  .venv\\Scripts\\python.exe C:\\Trading\\_research\\download_binance_flow.py --test
  .venv\\Scripts\\python.exe C:\\Trading\\_research\\download_binance_flow.py
Re-running resumes: finished months are skipped. Only Python standard library is used.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
OUT = Path(r"C:\Trading\_research\binance_flow")
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "SUIUSDT", "NEARUSDT",
                   "WLDUSDT", "ZECUSDT", "HYPEUSDT", "ENAUSDT", "ONDOUSDT", "TIAUSDT", "APTUSDT", "INJUSDT",
                   "ARBUSDT", "UNIUSDT", "LINKUSDT", "AVAXUSDT", "AAVEUSDT", "OPUSDT", "STRKUSDT", "ATOMUSDT",
                   "LTCUSDT", "BNBUSDT", "WIFUSDT", "PEPEUSDT", "1000PEPEUSDT", "SEIUSDT", "FILUSDT", "DOTUSDT"]
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
UA = {"User-Agent": "TradeGuard-research/1.0"}


# ----------------------------------------------------------------------------- network
def http_get(url: str, tries: int = 4) -> bytes | None:
    """Return body, or None on 404. Retries other errors with backoff."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # network hiccup
            err = e
        time.sleep(1.5 * 2 ** k)
    raise RuntimeError(f"failed: {url}: {err}")


def list_keys(prefix: str) -> list[str]:
    keys, marker = [], None
    while True:
        q = {"delimiter": "/", "prefix": prefix}
        if marker:
            q["marker"] = marker
        body = http_get(BUCKET + "?" + urllib.parse.urlencode(q))
        if body is None:
            return keys
        root = ET.fromstring(body)
        page = [e.text for e in root.findall("s3:Contents/s3:Key", NS)]
        keys += page
        if root.findtext("s3:IsTruncated", namespaces=NS) != "true" or not page:
            return keys
        marker = root.findtext("s3:NextMarker", namespaces=NS) or page[-1]


def fetch_zip_rows(key: str) -> list[list[str]] | None:
    """Download zip + CHECKSUM, verify sha256, return CSV rows without header."""
    data = http_get(FILES + key)
    if data is None:
        return None
    chk = http_get(FILES + key + ".CHECKSUM")
    if chk is not None:
        want = chk.decode().split()[0].strip().lower()
        if hashlib.sha256(data).hexdigest() != want:
            raise RuntimeError(f"checksum mismatch: {key}")
    return parse_zip(data)


def parse_zip(data: bytes) -> list[list[str]]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = z.namelist()[0]
        text = z.read(name).decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(text)))
    return [r for r in rows if r and not is_header(r)]


def is_header(row: list[str]) -> bool:
    first = row[0].strip()
    return not (first[:1].isdigit() or first[:1] == "-")


# ----------------------------------------------------------------------------- normalizers
def to_ms(value: str) -> int:
    v = value.strip()
    if v.replace(".", "").isdigit():
        x = int(float(v))
        return x // 1000 if x > 10**14 else x          # microseconds in some newer files
    return int(datetime.strptime(v[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1000)


KL_HEAD = ["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote"]
def norm_klines(rows):
    return [[to_ms(r[0]), r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[9], r[10]] for r in rows]

MT_HEAD = ["ts", "open_interest", "open_interest_value", "top_trader_ls_ratio_accounts", "top_trader_ls_ratio_positions",
           "ls_ratio_accounts", "taker_buy_sell_vol_ratio"]
def norm_metrics(rows):
    # create_time, symbol, sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio,
    # sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio
    return [[to_ms(r[0])] + r[2:8] for r in rows]

BD_HEAD = None   # dynamic: one column per percentage level found in the data
def _pct(v: str) -> float:
    return float(v)
def norm_bookdepth(rows):
    """timestamp, percentage, depth, notional -> last snapshot per 5 minutes, long format:
    one row per 5-minute slot and level: ts, pct, depth, notional."""
    snaps: dict[int, dict[float, tuple[str, str]]] = {}
    for r in rows:
        snaps.setdefault(to_ms(r[0]), {})[_pct(r[1])] = (r[2], r[3])
    per_min: dict[int, dict[float, tuple[str, str]]] = {}
    for ts in sorted(snaps):
        per_min[ts // 300000 * 300000] = snaps[ts]
    return [[m, p, d, n] for m, lv in sorted(per_min.items()) for p, (d, n) in sorted(lv.items())]
BD_HEAD = ["ts", "pct", "depth", "notional"]

FR_HEAD = ["ts", "funding_interval_hours", "funding_rate"]
def norm_funding(rows):
    return [[to_ms(r[0]), r[1], r[2]] for r in rows]


# ----------------------------------------------------------------------------- jobs
def write_month(path: Path, head: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keyf = (lambda r: (int(r[0]), float(r[1]))) if head and len(head) > 1 and head[1] == "pct" else (lambda r: int(r[0]))
    rows = sorted({keyf(r): r for r in rows}.values(), key=keyf)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    os.replace(tmp, path)


def month_of(key: str) -> str:
    stem = key.rsplit("/", 1)[-1].replace(".zip", "")
    parts = stem.split("-")
    return f"{parts[-3]}-{parts[-2]}" if len(parts[-1]) == 2 and len(parts[-2]) == 2 and len(parts[-3]) == 4 else f"{parts[-2]}-{parts[-1]}"


def plan(symbol: str, start: str, end_month: str):
    """Yield (kind, month, [keys], head, normalizer). Daily kinds are grouped per month."""
    jobs = []
    cur_month = date.today().strftime("%Y-%m")
    # klines 1m: monthly archives for complete months, daily for the current month
    mk = [k for k in list_keys(f"data/futures/um/monthly/klines/{symbol}/1m/") if k.endswith(".zip")]
    have = set()
    for k in mk:
        m = month_of(k)
        if start[:7] <= m <= end_month:
            jobs.append(("klines_1m", m, [k], KL_HEAD, norm_klines)); have.add(m)
    dk = [k for k in list_keys(f"data/futures/um/daily/klines/{symbol}/1m/") if k.endswith(".zip")]
    by_m: dict[str, list[str]] = {}
    for k in dk:
        m = month_of(k)
        if m not in have and start[:7] <= m and k.rsplit("-", 3)[-3:] and k[-14:-4] >= start:
            by_m.setdefault(m, []).append(k)
    jobs += [("klines_1m", m, ks, KL_HEAD, norm_klines) for m, ks in by_m.items()]
    for kind, prefix, head, fn in [("metrics", "metrics", MT_HEAD, norm_metrics),
                                   ("bookDepth", "bookDepth", BD_HEAD, norm_bookdepth)]:
        keys = [k for k in list_keys(f"data/futures/um/daily/{prefix}/{symbol}/") if k.endswith(".zip") and k[-14:-4] >= start]
        by_m = {}
        for k in keys:
            by_m.setdefault(month_of(k), []).append(k)
        jobs += [(kind, m, ks, head, fn) for m, ks in by_m.items()]
    fk = [k for k in list_keys(f"data/futures/um/monthly/fundingRate/{symbol}/") if k.endswith(".zip")]
    jobs += [("funding", month_of(k), [k], FR_HEAD, norm_funding) for k in fk if month_of(k) >= start[:7]]
    return [(symbol, *j, j[1] == cur_month) for j in jobs]


def run_job(out: Path, job) -> tuple[str, int, list[str]]:
    symbol, kind, month, keys, head, fn, current = job
    path = out / kind / symbol / f"{month}.csv.gz"
    if path.exists() and not current:
        return "skip", 0, []
    rows, missing = [], []
    for k in sorted(keys):
        r = fetch_zip_rows(k)
        if r is None:
            missing.append(k); continue
        rows += fn(r)
    if rows:
        write_month(path, head, rows)
    return "done", len(rows), missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", help="comma separated, default: 32 liquid USDT perpetuals")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--test", action="store_true", help="BTCUSDT, Sept 2026 only, to check that everything works")
    ap.add_argument("--kinds", default="klines_1m,metrics,bookDepth,funding", help="subset of data kinds to download")
    ap.add_argument("--symbols-file", help="file with comma/line separated symbols")
    a = ap.parse_args()
    out = Path(a.out)
    if a.test:
        symbols, start, end_month, out = ["BTCUSDT"], "2026-09-01", "2026-09", out / "_test"
    else:
        symbols = a.symbols.split(",") if a.symbols else DEFAULT_SYMBOLS
        if a.symbols_file:
            symbols = [x.strip() for x in Path(a.symbols_file).read_text(encoding="utf-8").replace("\n", ",").split(",") if x.strip()]
        start, end_month = a.start, date.today().strftime("%Y-%m")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Планирую загрузку: {len(symbols)} монет с {start} -> {out}")
    jobs, absent = [], []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for sym, js in zip(symbols, ex.map(lambda s: plan(s, start, end_month), symbols)):
            (jobs.extend(js) if js else absent.append(sym))
    kinds = set(a.kinds.split(","))
    jobs = [j for j in jobs if j[1] in kinds]
    if a.test:
        jobs = [j for j in jobs if j[2] == "2026-09"]
        jobs = [(s, k, m, ks[:3], h, f, c) for s, k, m, ks, h, f, c in jobs]
    print(f"Заданий (монета × тип × месяц): {len(jobs)}. Нет на Binance: {absent or 'нет'}")
    report = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbols": symbols, "absent": absent,
              "start": start, "missing_files": [], "rows": {}}
    done = 0; t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_job, out, j): j for j in jobs}
        for f in cf.as_completed(futs):
            j = futs[f]
            try:
                status, n, missing = f.result()
            except Exception as e:
                print(f"  ОШИБКА {j[0]} {j[1]} {j[2]}: {e}"); report["missing_files"].append(f"ERROR {j[0]} {j[1]} {j[2]}: {e}")
                continue
            report["missing_files"] += missing
            key = f"{j[0]}/{j[1]}"; report["rows"][key] = report["rows"].get(key, 0) + n
            done += 1
            if done % 25 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} ({el/60:.1f} мин, осталось ~{el/done*(len(jobs)-done)/60:.0f} мин)")
    size = sum(p.stat().st_size for p in out.rglob("*.csv.gz"))
    report["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds"); report["size_mb"] = round(size / 1e6, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"ГОТОВО. Размер {size/1e6:.0f} МБ, пропущенных/ошибочных файлов: {len(report['missing_files'])}. Отчёт: {out / 'report.json'}")


if __name__ == "__main__":
    main()
