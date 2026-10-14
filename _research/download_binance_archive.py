"""История ВСЕХ USDT-перпетуалов Binance, включая удалённые (без ошибки выжившего).

Источник: публичный архив data.binance.vision (без ключей). Скачивает дневные свечи 1d
(месячные архивы + дневные за текущий месяц) и funding rate, проверяет .CHECKSUM,
сохраняет в CSV.gz и пишет отчёт с пропусками и статусом ACTIVE / DELISTED.

Запуск: python download_binance_archive.py [--out binance_all] [--workers 8] [--only BTCUSDT,ETHUSDT]
Повторный запуск докачивает только недостающее (кеш zip в <out>/_zip).
Только стандартная библиотека Python.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Сам бакет S3 (тот же архив, что data.binance.vision; доступен там, где CDN закрыт).
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count",
              "taker_buy_volume", "taker_buy_quote_volume"]
# Порядок колонок в архиве klines (заголовок есть не всегда)
KLINE_RAW = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
             "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
FUND_COLS = ["calc_time", "funding_rate"]
DAY_MS = 86_400_000


def http_get(url: str, tries: int = 5) -> bytes | None:
    """GET с повтором при сетевых ошибках; None при 404."""
    delay = 2.0
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if i == tries - 1:
                raise
        time.sleep(delay)
        delay *= 2
    return None


def list_bucket(prefix: str, delimiter: bool = True) -> tuple[list[str], list[tuple[str, int]]]:
    """Все подпапки и файлы по префиксу (постранично через marker)."""
    dirs, files, marker = [], [], ""
    while True:
        q = {"prefix": prefix, "marker": marker}
        if delimiter:
            q["delimiter"] = "/"
        root = ET.fromstring(http_get(BUCKET + "?" + urllib.parse.urlencode(q)))
        dirs += [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS)]
        for c in root.findall("s3:Contents", NS):
            files.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        if root.find("s3:IsTruncated", NS).text != "true":
            return dirs, files
        nxt = root.find("s3:NextMarker", NS)
        marker = nxt.text if nxt is not None else (files[-1][0] if files else dirs[-1])


def fetch_zip(key: str, zip_dir: Path) -> tuple[bytes | None, str]:
    """Скачать zip и проверить sha256 по .CHECKSUM. Возвращает (данные, ошибка)."""
    local = zip_dir / key.split("/")[-1]
    if local.exists():
        return local.read_bytes(), ""
    data = http_get(f"{BUCKET}/{key}")
    if data is None:
        return None, "нет файла"
    chk = http_get(f"{BUCKET}/{key}.CHECKSUM")
    if chk is None:
        return None, "нет CHECKSUM"
    want = chk.decode().split()[0].lower()
    if hashlib.sha256(data).hexdigest() != want:
        return None, "CHECKSUM не совпал"
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, local)
    return data, ""


def fetch_many(keys: list[str], zip_dir: Path, workers: int = 8) -> list[tuple[bytes | None, str]]:
    """Параллельная загрузка файлов одного символа (запрос к архиву ~0.5 с, по одному — слишком долго)."""
    def one(k):
        try:
            return fetch_zip(k, zip_dir)
        except Exception as e:  # noqa: BLE001
            return None, repr(e)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, keys))


def parse_zip_csv(data: bytes, raw_cols: list[str]) -> list[dict]:
    """CSV из zip: с заголовком или без (в архивах встречаются оба варианта)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read(z.namelist()[0]).decode()
    rows = list(csv.reader(io.StringIO(text)))
    if rows and not rows[0][0].strip().lstrip("-").isdigit():
        header = [h.strip() for h in rows[0]]
        rows = rows[1:]
    else:
        header = raw_cols
    return [dict(zip(header, r)) for r in rows if r]


def merge_rows(rows: list[dict], key: str) -> list[dict]:
    """Без дублей по времени, по возрастанию."""
    seen = {}
    for r in rows:
        seen[int(r[key])] = r
    return [seen[k] for k in sorted(seen)]


def write_csv_gz(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    os.replace(tmp, path)


def symbol_job(sym: str, out: Path, today: dt.date) -> dict:
    zip_dir = out / "_zip" / sym
    info = {"symbol": sym, "errors": []}
    # --- свечи 1d
    _, mfiles = list_bucket(f"data/futures/um/monthly/klines/{sym}/1d/", delimiter=False)
    keys = [k for k, _ in mfiles if k.endswith(".zip")]
    cur_month = today.strftime("%Y-%m")
    _, dfiles = list_bucket(f"data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{cur_month}", delimiter=False)
    keys += [k for k, _ in dfiles if k.endswith(".zip")]
    # Если месячного архива за прошлый месяц ещё нет — берём его дневные архивы
    prev_month = (today.replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")
    if mfiles and not any(prev_month in k for k, _ in mfiles):
        _, pf = list_bucket(f"data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{prev_month}", delimiter=False)
        keys += [k for k, _ in pf if k.endswith(".zip")]
    rows = []
    for k, (data, err) in zip(keys, fetch_many(keys, zip_dir)):
        if err:
            info["errors"].append(f"{k.split('/')[-1]}: {err}")
            continue
        rows += parse_zip_csv(data, KLINE_RAW)
    rows = merge_rows(rows, "open_time")
    if rows:
        write_csv_gz(out / "klines_1d" / f"{sym}.csv.gz", KLINE_COLS, rows)
        t = [int(r["open_time"]) for r in rows]
        gaps = [(t[i - 1], t[i]) for i in range(1, len(t)) if t[i] - t[i - 1] > DAY_MS]
        info.update(first=ms_date(t[0]), last=ms_date(t[-1]), days=len(t),
                    missing_days=sum((b - a) // DAY_MS - 1 for a, b in gaps),
                    gaps=[[ms_date(a), ms_date(b), (b - a) // DAY_MS - 1] for a, b in gaps])
        traded = [int(r["open_time"]) for r in rows if float(r.get("quote_volume") or 0) > 0]
        # После делистинга Binance иногда месяцами отдаёт «пустые» свечи (объём 0, цена заморожена)
        info["last_traded"] = ms_date(traded[-1]) if traded else None
        last = dt.date.fromisoformat(info["last_traded"] or info["last"])
        info["status"] = "ACTIVE" if (today - last).days <= 7 else "DELISTED"
    else:
        info.update(days=0, status="NO_DATA")
    # --- funding
    _, ffiles = list_bucket(f"data/futures/um/monthly/fundingRate/{sym}/", delimiter=False)
    frows = []
    fkeys = [k for k, _ in ffiles if k.endswith(".zip")]
    for k, (data, err) in zip(fkeys, fetch_many(fkeys, zip_dir)):
        if err:
            info["errors"].append(f"{k.split('/')[-1]}: {err}")
            continue
        frows += parse_zip_csv(data, ["calc_time", "funding_interval_hours", "last_funding_rate"])
    for r in frows:
        r["funding_rate"] = r.get("last_funding_rate", r.get("funding_rate", ""))
    frows = merge_rows(frows, "calc_time")
    info["funding"] = bool(frows)
    if frows:
        write_csv_gz(out / "funding" / f"{sym}.csv.gz", FUND_COLS, frows)
    return info


def ms_date(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date().isoformat()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("binance_all")))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    today = dt.datetime.now(dt.timezone.utc).date()
    if a.only:
        syms = a.only.split(",")
    else:
        dirs, _ = list_bucket("data/futures/um/monthly/klines/")
        syms = sorted({d.rstrip("/").split("/")[-1] for d in dirs})
        syms = [s for s in syms if s.endswith("USDT") and re.fullmatch(r"[0-9A-Z]+", s)]
    print(f"символов: {len(syms)}", flush=True)
    report = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(symbol_job, s, out, today): s for s in syms}
        for i, f in enumerate(as_completed(futs), 1):
            s = futs[f]
            try:
                report[s] = f.result()
            except Exception as e:  # noqa: BLE001 — один символ не должен ронять загрузку
                report[s] = {"symbol": s, "status": "ERROR", "errors": [repr(e)]}
            if i % 25 == 0 or i == len(syms):
                print(f"{i}/{len(syms)}", flush=True)
    write_report(out, report, today)


def write_report(out: Path, report: dict, today: dt.date) -> None:
    def du(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*.csv.gz")) if p.exists() else 0
    st = [r.get("status") for r in report.values()]
    summary = {"date": today.isoformat(), "symbols": len(report), "active": st.count("ACTIVE"),
               "delisted": st.count("DELISTED"), "no_data": st.count("NO_DATA"), "error": st.count("ERROR"),
               "csv_mb": round(du(out) / 1e6, 1)}
    (out / "report.json").write_text(json.dumps({"summary": summary, "symbols": report}, indent=1), encoding="utf-8")
    gaps = sorted(((g[2], s, g[0], g[1]) for s, r in report.items() for g in r.get("gaps", [])), reverse=True)[:10]
    errs = [(s, e) for s, r in report.items() for e in r.get("errors", [])]
    dates = [r["first"] for r in report.values() if r.get("first")]
    lines = [f"# Архив Binance USDT-перпетуалов ({today})", "",
             f"Символов: {summary['symbols']}, активных {summary['active']}, удалённых {summary['delisted']}, "
             f"без данных {summary['no_data']}, ошибок {summary['error']}. CSV: {summary['csv_mb']} МБ.",
             f"Диапазон: {min(dates) if dates else '-'} … {today}.", "", "## Топ-10 пропусков (дней)"]
    lines += [f"- {s}: {n} дн. между {a} и {b}" for n, s, a, b in gaps] or ["- нет"]
    lines += ["", f"## Ошибки загрузки ({len(errs)})"] + [f"- {s}: {e}" for s, e in errs[:50]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    sys.exit(main())
