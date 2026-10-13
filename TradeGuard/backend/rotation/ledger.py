"""SQLite ledger for the rotation PAPER portfolio (separate from multi_market databases)."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .engine import DayResult, PaperState

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS days(
    day INTEGER PRIMARY KEY, date TEXT NOT NULL, equity_before REAL, price_pnl REAL, funding_pnl REAL,
    costs REAL, equity REAL, gross REAL, net REAL, btc_close REAL, mode TEXT, processed_at TEXT,
    refreshed TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS trades(
    id INTEGER PRIMARY KEY AUTOINCREMENT, day INTEGER, symbol TEXT, qty REAL, price REAL, notional REAL,
    cost REAL, reason TEXT, observed_price REAL);
CREATE TABLE IF NOT EXISTS positions(day INTEGER, symbol TEXT, qty REAL, price REAL, PRIMARY KEY(day, symbol));
CREATE TABLE IF NOT EXISTS targets(day INTEGER, symbol TEXT, weight REAL, PRIMARY KEY(day, symbol));
"""


def day_date(day: int) -> str:
    return datetime.fromtimestamp(day * 86400, timezone.utc).strftime("%Y-%m-%d")


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def meta(self, key: str, default: str | None = None) -> str | None:
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, value))

    def load_state(self) -> PaperState | None:
        row = self.db.execute("SELECT body FROM state WHERE id=1").fetchone()
        if not row:
            return None
        d = json.loads(row[0])
        d["tranches"] = {int(k): v for k, v in d["tranches"].items()}
        return PaperState(**d)

    def init_state(self, state: PaperState, start_day: int) -> None:
        with self.db:
            self.db.execute("INSERT INTO state VALUES(1, ?)", (json.dumps(asdict(state)),))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('start_day', ?)", (str(start_day),))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('initial_capital', ?)", (str(state.equity),))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('created_at', ?)",
                            (datetime.now(timezone.utc).isoformat(timespec="seconds"),))

    def record(self, res: DayResult, state: PaperState, *, mode: str, btc_close: float | None,
               observed: dict[str, float] | None = None) -> None:
        """Atomically store one processed day together with the new state."""
        observed = observed or {}
        with self.db:
            self.db.execute("UPDATE state SET body=? WHERE id=1", (json.dumps(asdict(state)),))
            self.db.execute(
                "INSERT INTO days VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (res.day, day_date(res.day), res.equity_before, res.price_pnl, res.funding_pnl, res.costs,
                 res.equity, res.gross_exposure, res.net_exposure, btc_close, mode,
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(res.refreshed_tranches),
                 json.dumps(res.notes, ensure_ascii=False)))
            self.db.executemany(
                "INSERT INTO trades(day,symbol,qty,price,notional,cost,reason,observed_price) VALUES(?,?,?,?,?,?,?,?)",
                [(res.day, t.symbol, t.qty, t.price, t.notional, t.cost, t.reason, observed.get(t.symbol))
                 for t in res.trades])
            self.db.executemany("INSERT INTO positions VALUES(?,?,?,?)",
                                [(res.day, s, q, p) for s, (q, p) in res.positions.items()])
            self.db.executemany("INSERT INTO targets VALUES(?,?,?)",
                                [(res.day, s, w) for s, w in res.target.items()])

    # ---- queries for the report ----
    def days(self) -> list[sqlite3.Row]:
        self.db.row_factory = sqlite3.Row
        return self.db.execute("SELECT * FROM days ORDER BY day").fetchall()

    def positions(self, day: int) -> list[sqlite3.Row]:
        self.db.row_factory = sqlite3.Row
        return self.db.execute("SELECT * FROM positions WHERE day=? ORDER BY qty*price DESC", (day,)).fetchall()

    def trades(self, limit: int = 200) -> list[sqlite3.Row]:
        self.db.row_factory = sqlite3.Row
        return self.db.execute("SELECT * FROM trades ORDER BY day DESC, abs(notional) DESC LIMIT ?", (limit,)).fetchall()
