"""Проверка здоровья ботов: только смотрит и пишет, ничего не запускает и не останавливает.

Запуск: Health-Check.bat (или python scripts\\health_check.py).
Пишет data\\control\\health_check.json (health.json — файл сторожа, его не трогаем) и печатает короткий отчёт:
  - сканер (порт 8780, ответ /api/status, жив ли цикл сделок), пульт (порт 8790);
  - бот «Капитуляция» и запись потока: держат ли они свой файл блокировки (значит, процесс жив);
  - свежесть данных: отчёт капитуляции, запись потока, пересчёт ротации;
  - свободное место на диске и размер базы сканера;
  - дата последнего бекапа в _backups.
"""
import datetime as dt
import json
import os
import shutil
import socket
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CTRL = DATA / "control"
DISK_MIN_GB = 30
EXECUTION_STALE_S = 60


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def scanner_status():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8780/api/status", timeout=10) as r:
            return json.loads(r.read())
    except Exception:
        return None


def lock_held(path: Path):
    """True if a process holds the lock (bot alive), False if free, None if unknown."""
    if not path.exists():
        return False
    try:
        import msvcrt
    except ImportError:
        return None
    with path.open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def age_min(path: Path):
    return round((time.time() - path.stat().st_mtime) / 60) if path.exists() else None


def check() -> dict:
    h = {"checked": dt.datetime.now().isoformat(timespec="seconds"), "problems": []}
    st = scanner_status() if port_open(8780) else None
    h["scanner"] = "ok" if st else ("порт открыт, но не отвечает" if port_open(8780) else "не запущен")
    if st:
        real = st.get("real") or {}
        h["real_trading"] = "ВКЛЮЧЕНА" if real.get("armed") else ("ключ подключён, входы выключены" if real.get("connected") else "выключена (ключ не введён)")
        h["real_position"] = bool(real.get("position"))
        # Процесс отвечает, но цикл сделок мог упасть или зависнуть: тогда стопы и цели не сопровождаются.
        tick = st.get("last_execution_tick")
        lag = round(st["now"] - tick) if tick and st.get("now") else None
        h["scanner_execution_lag_s"] = lag
        if st.get("state") == "DEGRADED":
            h["scanner"] = "сбой цикла: " + str(st.get("error") or "")[:200]
            h["problems"].append("сканер: " + h["scanner"])
        elif lag is not None and lag > EXECUTION_STALE_S:
            h["scanner"] = f"цикл сделок не обновлялся {lag} с"
            h["problems"].append("сканер: " + h["scanner"])
    else:
        h["problems"].append("сканер: " + h["scanner"])
    h["panel"] = "ok" if port_open(8790) else "не запущен"
    for name, lock in (("capitulation", DATA / "capitulation" / "bot.lock"), ("flow", DATA / "flow" / "recorder.lock")):
        held = lock_held(lock)
        h[name] = "ok" if held else ("не запущен" if held is False else "неизвестно")
        if held is False:
            h["problems"].append(f"{name}: не запущен")
    h["capitulation_report_age_min"] = age_min(DATA / "capitulation" / "report.html")
    h["flow_status_age_min"] = age_min(DATA / "flow" / "status.json")
    h["rotation_log_age_h"] = (lambda m: None if m is None else round(m / 60, 1))(age_min(DATA / "rotation" / "update.log"))
    if (h["flow_status_age_min"] or 0) > 10:
        h["problems"].append(f"запись потока не обновлялась {h['flow_status_age_min']} мин")
    if (h["rotation_log_age_h"] or 0) > 30:
        h["problems"].append(f"ротация не пересчитывалась {h['rotation_log_age_h']} ч")
    free = shutil.disk_usage(ROOT).free / 1e9
    db = DATA / "multi_market" / "state.sqlite"
    h["disk_free_gb"] = round(free, 1)
    h["scanner_db_gb"] = round(db.stat().st_size / 1e9, 2) if db.exists() else 0
    if free < DISK_MIN_GB:
        h["problems"].append(f"мало места на диске: {free:.0f} ГБ")
    backups = sorted((ROOT.parent / "_backups").glob("Trading_backup_*.zip"))
    h["last_backup"] = backups[-1].name if backups else None
    return h


def main() -> int:
    h = check()
    CTRL.mkdir(parents=True, exist_ok=True)
    tmp = CTRL / "health_check.tmp"
    tmp.write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, CTRL / "health_check.json")
    for k, v in h.items():
        if k != "problems":
            print(f"{k}: {v}")
    print("ПРОБЛЕМЫ: " + ("; ".join(h["problems"]) if h["problems"] else "нет"))
    print(r"Сохранено в data\control\health_check.json")
    return 1 if h["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
