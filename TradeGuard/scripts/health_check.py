"""Проверка здоровья ботов: только смотрит и пишет, ничего не запускает и не останавливает.

Запуск: Health-Check.bat (или python scripts\\health_check.py).
Пишет data\\control\\health_check.json (health.json — файл сторожа, его не трогаем) и печатает короткий отчёт:
  - новый ИИ (порт 8800) и его реальная торговля (/api/real), пульт (порт 8790);
  - пауза (Pause-Vivaly.bat) и сторож: обновлял ли он data\\control\\health.json последние 10 минут;
  - запись потока: держит ли она свой файл блокировки (значит, процесс жив);
  - свежесть данных: запись потока;
  - свободное место на диске;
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


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def real_status():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8800/api/real", timeout=10) as r:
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
    h["panel"] = "ok" if port_open(8790) else "не запущен"
    h["vivaly"] = "ok" if port_open(8800) else "не запущен"
    if h["vivaly"] != "ok":
        h["problems"].append("новый ИИ: не запущен")
    real = real_status() if h["vivaly"] == "ok" else None
    if real:
        h["real_trading"] = "ВКЛЮЧЕНА" if real.get("armed") else ("ключ подключён, входы выключены" if real.get("connected") else "выключена (ключ не подключён)")
        h["real_positions"] = len(real.get("positions") or [])
    h["pause"] = "НА ПАУЗЕ (Resume-Vivaly.bat снимает)" if (DATA / "vivaly" / "pause.flag").exists() else "нет"
    h["watchdog_age_min"] = age_min(CTRL / "health.json")
    if h["watchdog_age_min"] is None or h["watchdog_age_min"] > 10:
        h["problems"].append("сторож не работает: запустите Install-Restart-Helper.bat")
    for name, lock in (("flow", DATA / "flow" / "recorder.lock"),):
        held = lock_held(lock)
        h[name] = "ok" if held else ("не запущен" if held is False else "неизвестно")
        if held is False:
            h["problems"].append(f"{name}: не запущен")
    h["flow_status_age_min"] = age_min(DATA / "flow" / "status.json")
    if (h["flow_status_age_min"] or 0) > 10:
        h["problems"].append(f"запись потока не обновлялась {h['flow_status_age_min']} мин")
    free = shutil.disk_usage(ROOT).free / 1e9
    h["disk_free_gb"] = round(free, 1)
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
