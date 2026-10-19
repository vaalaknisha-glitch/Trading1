"""python -m backend.capitulation {run|once|report|status}

run    — work forever: a cycle 8 s after every 5-minute bar close (use the .bat / scheduled task).
once   — warm up and run a single cycle now (check that everything works).
report — rebuild the HTML report.
status — short summary in the console.
"""
from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import time
import webbrowser

from .config import BotConfig
from .ledger import Ledger
from .report import build

BAR = 300


def setup_logging(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(d / "bot.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[h, logging.StreamHandler(sys.stdout)] if sys.stdout else [h])
    logging.getLogger("httpx").setLevel(logging.WARNING)


class Lock:
    """Exclusive lock held for the whole process lifetime (msvcrt on Windows, fcntl elsewhere).
    A crashed process releases it automatically."""
    def __init__(self, p: Path, busy: str = "Бот уже запущен."):
        self.p, self.busy = p, busy

    def __enter__(self):
        self.f = open(self.p, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0); msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(self.busy)
        return self

    def __exit__(self, *a):
        self.f.close()


def make_bot(cfg: BotConfig, ledger: Ledger):
    import joblib
    from .data import BinanceClient
    from .engine import Bot
    bundle = joblib.load(cfg.model_path) if cfg.model_path.exists() else None
    return Bot(cfg, BinanceClient(), ledger, bundle)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m backend.capitulation")
    ap.add_argument("cmd", choices=["run", "once", "report", "status"])
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    cfg = BotConfig()
    d = Path(cfg.data_dir); setup_logging(d)
    log = logging.getLogger("capitulation")
    ledger = Ledger(d / "bot.sqlite"); rep = d / "report.html"
    if a.cmd == "report":
        build(ledger, cfg, rep); print(rep.resolve())
    elif a.cmd == "status":
        for b, cap in (("RULE", cfg.rule_capital), ("AI", cfg.ai_capital)):
            n = ledger.db.execute("SELECT COUNT(*) FROM trades WHERE brain=? AND closed_ms IS NOT NULL", (b,)).fetchone()[0]
            print(f"{b}: капитал {ledger.equity(b, cap):.2f}, закрытых сделок {n}, открыто {len(ledger.open_trades(b))}")
        c = ledger.db.execute("SELECT * FROM cycles ORDER BY ms DESC LIMIT 1").fetchone()
        print("последний цикл:", time.strftime("%d.%m %H:%M:%S", time.localtime(c["ms"] / 1000)) if c else "нет")
    elif a.cmd == "once":
        with Lock(d / "bot.lock", "Бот уже работает (run) — разовый цикл не нужен, ничего не сделано."):
            bot = make_bot(cfg, ledger)
            now = int(time.time() * 1000); bot.warmup(now)
            r = bot.cycle(int(time.time() * 1000))
            print(f"Монет с актуальными данными: {r['symbols_ok']}/{len(cfg.symbols)}; кандидатов: {len(r['candidates'])}; "
                  f"цикл {r['seconds']:.1f} с; использовано веса Binance {bot.client.weight_used}/2400 в минуту")
            for s, ra, aa in r["results"]:
                print(f"  {s}: правило {ra}, ИИ {aa}")
            build(ledger, cfg, rep); print("Отчёт:", rep.resolve())
        if a.open:
            webbrowser.open(rep.resolve().as_uri())
    else:
        with Lock(d / "bot.lock"):
            bot = make_bot(cfg, ledger)
            if ledger.meta("started_ms") is None:
                ledger.set_meta("started_ms", int(time.time() * 1000))
            while True:
                try:
                    bot.warmup(int(time.time() * 1000)); break
                except Exception as e:
                    log.error("warmup failed: %s; retry in 60 s", e); time.sleep(60)
            build(ledger, cfg, rep)
            if a.open:
                webbrowser.open(rep.resolve().as_uri())
            while True:
                nxt = (int(time.time()) // BAR + 1) * BAR + 8
                time.sleep(max(1, nxt - time.time()))
                try:
                    r = bot.cycle(int(time.time() * 1000))
                    if r["candidates"] or r["closed"]:
                        log.info("cycle: ok=%d candidates=%s closed=%d %.1fs", r["symbols_ok"], r["candidates"], r["closed"], r["seconds"])
                except Exception as e:
                    log.exception("cycle failed: %s", e)
                    ledger.log_cycle(int(time.time() * 1000), None, 0, 0, 0, str(e)[:500])
                try:
                    build(ledger, cfg, rep)
                except Exception as e:
                    log.exception("report failed: %s", e)


if __name__ == "__main__":
    main()
