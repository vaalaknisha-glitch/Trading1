"""История funding Bybit (USDT-перпетуалы) для сверки с Binance (FINDINGS §13–14).

Публичный REST Bybit v5 без ключей. Сохраняет _research/bybit_funding/{SYMBOL}.csv.gz
(calc_time в мс UTC, funding_rate). Повторный запуск докачивает только новое.
Запуск на Windows: Fetch-Bybit-Funding.bat (из облака Claude Bybit недоступен).
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.bybit.com"
OUT = Path(__file__).with_name("bybit_funding")
START_MS = 1_609_459_200_000          # 2021-01-01
PAUSE = 0.12                          # ~8 запросов/с, ниже публичного лимита


def get(path: str, **params) -> dict:
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.loads(r.read())
            if d.get("retCode") == 0:
                return d["result"]
            if d.get("retCode") == 10006:          # лимит запросов
                time.sleep(5)
                continue
            raise RuntimeError(f"{path} {params}: {d.get('retCode')} {d.get('retMsg')}")
        except (OSError, TimeoutError) as e:
            if i == 5:
                raise
            time.sleep(2 ** i)
            last = e  # noqa: F841
    raise RuntimeError(f"{path}: не удалось после повторов")


def symbols() -> list[str]:
    out, cursor = [], ""
    while True:
        r = get("/v5/market/instruments-info", category="linear", limit=1000, cursor=cursor)
        out += [x["symbol"] for x in r["list"] if x.get("quoteCoin") == "USDT" and x.get("contractType") == "LinearPerpetual"]
        cursor = r.get("nextPageCursor") or ""
        if not cursor:
            return sorted(out)


def read_existing(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    with gzip.open(path, "rt", newline="") as f:
        return {int(r["calc_time"]): r["funding_rate"] for r in csv.DictReader(f)}


def fetch_symbol(sym: str) -> int:
    path = OUT / f"{sym}.csv.gz"
    rows = read_existing(path)
    since = max(rows) if rows else START_MS
    end = int(time.time() * 1000)
    added = 0
    while end > since:
        r = get("/v5/market/funding/history", category="linear", symbol=sym, startTime=since, endTime=end, limit=200)
        lst = r.get("list") or []
        time.sleep(PAUSE)
        if not lst:
            break
        for x in lst:
            t = int(x["fundingRateTimestamp"])
            if t not in rows:
                rows[t] = x["fundingRate"]
                added += 1
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if oldest >= end or len(lst) < 200:
            break
        end = oldest - 1
    if added:
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["calc_time", "funding_rate"])
            for t in sorted(rows):
                w.writerow([t, rows[t]])
        os.replace(tmp, path)
    return added


def main() -> None:
    OUT.mkdir(exist_ok=True)
    syms = symbols()
    print(f"Bybit USDT-перпетуалов: {len(syms)}", flush=True)
    errors = []
    for i, s in enumerate(syms, 1):
        try:
            n = fetch_symbol(s)
        except Exception as e:  # noqa: BLE001 — одна монета не должна останавливать загрузку
            errors.append(f"{s}: {e}")
            n = -1
        if i % 20 == 0 or i == len(syms):
            print(f"{i}/{len(syms)}  {s}: +{n}", flush=True)
    (OUT / "errors.txt").write_text("\n".join(errors), encoding="utf-8")
    print(f"Готово. Ошибок: {len(errors)}. Можно закрыть окно.")


if __name__ == "__main__":
    sys.exit(main())
