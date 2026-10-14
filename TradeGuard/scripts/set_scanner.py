"""Change multi_market PAPER settings (stored in state.sqlite kv 'settings'). Takes effect after a restart.
Usage: .venv\\Scripts\\python.exe scripts\\set_scanner.py watch_count=40 max_positions=8
"""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.multi_market.config import Settings  # validates ranges

db = Path(__file__).resolve().parents[1] / "data" / "multi_market" / "state.sqlite"
con = sqlite3.connect(db, timeout=60)
con.execute("BEGIN IMMEDIATE")
row = con.execute("SELECT v FROM kv WHERE k='settings'").fetchone()
settings = json.loads(row[0]) if row else {}
for arg in sys.argv[1:]:
    k, v = arg.split("=", 1)
    if k not in Settings.model_fields:
        sys.exit(f"unknown setting {k}")
    old = settings.get(k, Settings.model_fields[k].default)
    settings[k] = json.loads(v)
    print(f"{k}: {old} -> {settings[k]}")
settings = Settings(**settings).model_dump()
con.execute("INSERT OR REPLACE INTO kv VALUES('settings', ?)", (json.dumps(settings),))
con.commit()
con.close()
print("OK")
