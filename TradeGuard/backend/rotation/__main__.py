"""CLI: python -m backend.rotation {update|report|status|replay}

update  — fetch public Bybit data, process every completed UTC day since the last run, write report.
report  — rebuild the HTML report from the ledger.
status  — print a short summary.
replay  — run the same engine over research CSV history into a separate ledger (validation).
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import webbrowser

from .config import PROFILES, RotationConfig
from .engine import DAY_MS, PaperState, process_day
from .ledger import Ledger, day_date
from .report import COMPACT_ABOUT, build_report

LIVE_WINDOW_MS = 6 * 3_600_000   # a run within 6h after the daily close counts as on time


class RunLock:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > 3600:
            self.path.unlink()          # stale lock from a crashed run
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            sys.exit("Ротация уже обновляется другим процессом. Повторите позже.")
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *_):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


def _paths(cfg: RotationConfig, name: str | None = None):
    name = name or cfg.name
    d = Path(cfg.data_dir)
    return d / f"{name}.sqlite", d / f"{name}_report.html", d / f"{name}.lock"


TITLES = {"paper": "Ротация — PAPER", "compact": "Компактная ротация 2x — PAPER",
          "compact30": "Ротация 30 монет — PAPER"}
ABOUT = {"compact": COMPACT_ABOUT}


def cmd_update(cfg: RotationConfig, open_report: bool) -> None:
    from .data import fetch_live
    db, rep, lock = _paths(cfg)
    with RunLock(lock):
        ledger = Ledger(db)
        now_ms = int(time.time() * 1000)
        last_complete = now_ms // DAY_MS - 1
        state = ledger.load_state()
        if state is None:
            state = PaperState(equity=cfg.initial_capital, last_day=last_complete - 1)
            ledger.init_state(state, last_complete)
            print(f"[{cfg.name}] Создан виртуальный портфель {cfg.initial_capital:.0f} USDT, старт с закрытия {day_date(last_complete)}.")
        pending = list(range(state.last_day + 1, last_complete + 1))
        if not pending:
            print(f"Новых закрытых дней нет (последний обработан: {day_date(state.last_day)}).")
        else:
            first = pending[0] - cfg.history_days - cfg.tranches
            md, observed, info = asyncio.run(fetch_live(cfg, first, last_complete, set(state.qty),
                                                        funding_from=pending[0]))
            ledger.set_meta("universe", ",".join(info["universe"]))
            ledger.set_meta("universe_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
            btc_i = md.index.get("BTCUSDT")
            for day in pending:
                res = process_day(md, day, state, cfg)
                live = day == last_complete and now_ms - (day + 1) * DAY_MS <= LIVE_WINDOW_MS
                btc = float(md.closes[md.row(day), btc_i]) if btc_i is not None else None
                ledger.record(res, state, mode="LIVE" if live else "CATCHUP", btc_close=btc,
                              observed=observed if live else None)
                print(f"[{cfg.name}] {day_date(day)}: капитал {res.equity:.2f} USDT ({res.equity - res.equity_before:+.2f}), "
                      f"сделок {len(res.trades)}, позиций {len(res.positions)}")
                for n in res.notes:
                    print("  ! " + n)
        build_report(ledger, rep, TITLES.get(cfg.name, cfg.name), ABOUT.get(cfg.name))
        ledger.close()
    print(f"Отчёт: {rep.resolve()}")
    if open_report:
        webbrowser.open(rep.resolve().as_uri())


def cmd_status(cfg: RotationConfig) -> None:
    db, _, _ = _paths(cfg)
    if not db.exists():
        print(f"Портфель ещё не создан. Запустите: python -m backend.rotation --profile {cfg.name} update")
        return
    ledger = Ledger(db)
    days = ledger.days()
    cap0 = float(ledger.meta("initial_capital", "1000"))
    if not days:
        print("Нет обработанных дней."); return
    last = days[-1]
    print(f"Старт: {days[0]['date']}  последний день: {last['date']}  дней: {len(days)}")
    print(f"Капитал: {last['equity']:.2f} USDT ({(last['equity'] / cap0 - 1) * 100:+.2f} %)")
    print(f"Позиций: {len(ledger.positions(last['day']))}  брутто {last['gross'] * 100:.0f} %  нетто {last['net'] * 100:+.0f} %")


def cmd_replay(cfg: RotationConfig, csv_dir: Path, start: str | None, open_report: bool) -> None:
    from .data import load_research_csv
    md = load_research_csv(csv_dir, cfg)
    db, rep, _ = _paths(cfg, "replay" if cfg.name == "paper" else f"replay_{cfg.name}")
    db.unlink(missing_ok=True)
    ledger = Ledger(db)
    first = int(md.day_numbers[0]) + cfg.max_lookback + cfg.tranches
    if start:
        first = max(first, int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()) // 86400)
    state = PaperState(equity=cfg.initial_capital, last_day=first - 1)
    ledger.init_state(state, first)
    btc_i = md.index.get("BTCUSDT")
    for day in range(first, int(md.day_numbers[-1]) + 1):
        res = process_day(md, day, state, cfg)
        ledger.record(res, state, mode="REPLAY", btc_close=float(md.closes[md.row(day), btc_i]) if btc_i is not None else None)
    build_report(ledger, rep, TITLES.get(cfg.name, cfg.name) + " — историческая проверка (replay)", ABOUT.get(cfg.name))
    days = ledger.days()
    cap0 = cfg.initial_capital
    yrs = len(days) / 365
    print(f"Replay {days[0]['date']} … {days[-1]['date']}: {cap0:.0f} → {days[-1]['equity']:.2f} USDT, "
          f"{((days[-1]['equity'] / cap0) ** (1 / yrs) - 1) * 100:+.1f} %/год (сложный), "
          f"комиссии {sum(d['costs'] for d in days):.1f}, funding {sum(d['funding_pnl'] for d in days):+.1f}")
    ledger.close()
    print(f"Отчёт: {rep.resolve()}")
    if open_report:
        webbrowser.open(rep.resolve().as_uri())


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m backend.rotation")
    p.add_argument("--profile", choices=sorted(PROFILES), default="paper",
                   help="paper: основная ротация 1x; compact: 8+8 монет, 2x, для небольшого депозита")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update"); u.add_argument("--open", action="store_true")
    r = sub.add_parser("report"); r.add_argument("--open", action="store_true")
    sub.add_parser("status")
    rp = sub.add_parser("replay"); rp.add_argument("--csv-dir", default=r"C:\Trading\_research\csv")
    rp.add_argument("--start"); rp.add_argument("--open", action="store_true")
    a = p.parse_args()
    cfg = PROFILES[a.profile]
    if a.cmd == "update":
        cmd_update(cfg, a.open)
    elif a.cmd == "report":
        db, rep, _ = _paths(cfg)
        led = Ledger(db); build_report(led, rep, TITLES.get(cfg.name, cfg.name), ABOUT.get(cfg.name)); led.close(); print(f"Отчёт: {rep.resolve()}")
        if a.open:
            webbrowser.open(rep.resolve().as_uri())
    elif a.cmd == "status":
        cmd_status(cfg)
    else:
        cmd_replay(cfg, Path(a.csv_dir), a.start, a.open)


if __name__ == "__main__":
    main()
