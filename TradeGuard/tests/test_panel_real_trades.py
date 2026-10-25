import json
import sqlite3

from backend.panel import __main__ as panel


def test_real_trades_reads_all_and_folds_fills(tmp_path, monkeypatch):
    db_path = tmp_path / "live.sqlite"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE trades(id INTEGER PRIMARY KEY AUTOINCREMENT,symbol TEXT,opened REAL,closed REAL,body TEXT)")
    for i in range(120):  # more than the 100 the scanner status carries
        fills = [{"orderId": 1, "price": "1.0", "qty": "10"}, {"orderId": 2, "price": "1.1", "qty": "4"}, {"orderId": 3, "price": "1.2", "qty": "6"}]
        body = {"symbol": "XUSDT", "opened": i, "closed": i + 1, "entry_order_id": 1, "fills": fills, "pnl": 1.0,
                "decision": {"x": 1, "entry_values_r": {"LONG": 0.12, "SHORT": -0.3}}, "limits": {"leverage": 5}}
        db.execute("INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)", ("XUSDT", i, i + 1, json.dumps(body)))
    db.commit()
    db.close()
    monkeypatch.setattr(panel, "LIVE_DB", db_path)
    trades = panel.real_trades()["trades"]
    assert len(trades) == 120 and trades[0]["opened"] == 119  # newest first
    t = trades[0]
    assert "fills" not in t and "decision" not in t
    assert t["entry_values_r"] == {"LONG": 0.12, "SHORT": -0.3}  # the entry model's view is kept, the rest of decision is not
    assert abs(t["exit"] - (1.1 * 4 + 1.2 * 6) / 10) < 1e-12


def test_real_trades_without_database(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "LIVE_DB", tmp_path / "missing.sqlite")
    assert panel.real_trades() == {"trades": []}
