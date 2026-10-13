"""SQLite journal: every candidate signal (with all features and both brains' verdicts) and every virtual trade."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS signals(
    id INTEGER PRIMARY KEY AUTOINCREMENT, bar_ms INTEGER, decided_ms INTEGER, symbol TEXT,
    r1h REAL, vol_ratio REAL, book_thin REAL, rule INTEGER, ai_pred REAL, ai_side INTEGER,
    rule_action TEXT, ai_action TEXT, features TEXT, UNIQUE(symbol, bar_ms));
CREATE TABLE IF NOT EXISTS trades(
    id INTEGER PRIMARY KEY AUTOINCREMENT, brain TEXT, symbol TEXT, side INTEGER, signal_id INTEGER,
    opened_ms INTEGER, entry REAL, notional REAL, due_ms INTEGER,
    closed_ms INTEGER, exit REAL, ret REAL, pnl REAL, note TEXT);
CREATE TABLE IF NOT EXISTS cycles(ms INTEGER PRIMARY KEY, bar_ms INTEGER, symbols_ok INTEGER, candidates INTEGER,
    seconds REAL, error TEXT);
"""


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def meta(self, k: str, default=None):
        r = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def set_meta(self, k: str, v) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, json.dumps(v)))

    def equity(self, brain: str, capital: float) -> float:
        r = self.db.execute("SELECT COALESCE(SUM(pnl),0) FROM trades WHERE brain=? AND closed_ms IS NOT NULL", (brain,)).fetchone()
        return capital + float(r[0])

    def open_trades(self, brain: str | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM trades WHERE closed_ms IS NULL" + (" AND brain=?" if brain else "") + " ORDER BY opened_ms"
        return self.db.execute(q, (brain,) if brain else ()).fetchall()

    def add_signal(self, bar_ms, symbol, f, rule, ai_pred, ai_side, rule_action, ai_action) -> int | None:
        with self.db:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO signals(bar_ms,decided_ms,symbol,r1h,vol_ratio,book_thin,rule,ai_pred,ai_side,"
                "rule_action,ai_action,features) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (bar_ms, int(time.time() * 1000), symbol, f.get("r1h"), f.get("vol_ratio"), f.get("book_thin_1"),
                 int(bool(rule)), ai_pred, ai_side, rule_action, ai_action,
                 json.dumps({k: (None if isinstance(v, float) and v != v else v) for k, v in f.items()})))
            return cur.lastrowid if cur.rowcount else None

    def open_trade(self, brain, symbol, side, signal_id, opened_ms, entry, notional, due_ms) -> int:
        with self.db:
            return self.db.execute(
                "INSERT INTO trades(brain,symbol,side,signal_id,opened_ms,entry,notional,due_ms) VALUES(?,?,?,?,?,?,?,?)",
                (brain, symbol, side, signal_id, opened_ms, entry, notional, due_ms)).lastrowid

    def close_trade(self, tid, closed_ms, exit_price, ret, pnl, note) -> None:
        with self.db:
            self.db.execute("UPDATE trades SET closed_ms=?, exit=?, ret=?, pnl=?, note=? WHERE id=?",
                            (closed_ms, exit_price, ret, pnl, note, tid))

    def log_cycle(self, ms, bar_ms, ok, cands, secs, error=None) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO cycles VALUES(?,?,?,?,?,?)", (ms, bar_ms, ok, cands, secs, error))
