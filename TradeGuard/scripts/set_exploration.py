"""Set multi_market PAPER exploration_fraction (default 0 = off). Takes effect after Restart-Multi-Market.cmd.
Usage: .venv\\Scripts\\python.exe scripts\\set_exploration.py [fraction]
"""
import json
import sqlite3
import sys
from pathlib import Path

value = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
if not 0.0 <= value <= 1.0:
    sys.exit("fraction must be between 0 and 1")
db = Path(__file__).resolve().parents[1] / "data" / "multi_market" / "state.sqlite"
con = sqlite3.connect(db, timeout=60)
con.execute("BEGIN IMMEDIATE")
row = con.execute("SELECT v FROM kv WHERE k='settings'").fetchone()
settings = json.loads(row[0]) if row else {}
old = settings.get("exploration_fraction", 0.2)
settings["exploration_fraction"] = value
con.execute("INSERT OR REPLACE INTO kv VALUES('settings', ?)", (json.dumps(settings),))
con.commit()
con.close()
print(f"exploration_fraction: {old} -> {value}. Перезапустите сканер: Restart-Multi-Market.cmd")
