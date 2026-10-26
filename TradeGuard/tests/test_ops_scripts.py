import importlib.util
import sqlite3
import zipfile
from pathlib import Path

import backend.panel.__main__ as panel_main

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backup_takes_wal_sqlite_consistently(tmp_path, monkeypatch):
    bk = _script("backup_project")
    root = tmp_path / "Trading"
    (root / "TradeGuard" / "data").mkdir(parents=True)
    db = root / "TradeGuard" / "data" / "live.sqlite"
    w = sqlite3.connect(db)
    w.execute("PRAGMA journal_mode=WAL")
    w.execute("PRAGMA wal_autocheckpoint=0")
    w.execute("CREATE TABLE t(x)")
    w.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
    w.commit()  # rows sit in -wal only, the writer stays open
    assert (root / "TradeGuard" / "data" / "live.sqlite-wal").exists()
    monkeypatch.setattr(bk, "ROOT", root)
    monkeypatch.setattr(bk, "OUT", root / "_backups")
    (root / "_backups").mkdir()
    (root / "_backups" / "Trading_backup_2026-01-01_0000.tmp").write_bytes(b"x")
    bk.main()
    w.close()
    assert not list((root / "_backups").glob("*.tmp"))
    z = zipfile.ZipFile(next((root / "_backups").glob("Trading_backup_*.zip")))
    names = z.namelist()
    assert "TradeGuard/data/live.sqlite" in names and not any(n.endswith(("-wal", "-shm")) for n in names)
    out = tmp_path / "x.sqlite"
    out.write_bytes(z.read("TradeGuard/data/live.sqlite"))
    assert sqlite3.connect(out).execute("SELECT COUNT(*) FROM t").fetchone()[0] == 100


def test_restart_log_reads_only_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_main, "CTRL", tmp_path)
    assert panel_main.restart_log() == []
    (tmp_path / "restart.log").write_text("".join(f"line {i:05d}\n" for i in range(20000)), encoding="utf-8")
    got = panel_main.restart_log(lines=5000, tail=1000)
    assert got[0] == "line 19999" and all(g.startswith("line ") and len(g) == 10 for g in got)
    assert len(got) < 100


def test_helper_rotates_log_and_finds_last_backup(tmp_path, monkeypatch):
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "LOG_MAX", 100)
    monkeypatch.setattr(rh, "HEALTH", tmp_path / "health.json")
    monkeypatch.setattr(rh, "BACKUPS", tmp_path)
    (tmp_path / "restart.log").write_text("x" * 200, encoding="utf-8")
    rh.log("hello")
    assert (tmp_path / "restart.log.1").stat().st_size == 200
    assert (tmp_path / "restart.log").read_text(encoding="utf-8").endswith("hello\n")
    (tmp_path / "Trading_backup_2026-10-17_0400.zip").write_bytes(b"")
    (tmp_path / "Trading_backup_2026-10-18_0405.zip").write_bytes(b"")
    assert rh.Watchdog().last_backup == "2026-10-18"


def test_flow_cleanup_keeps_last_14_days(tmp_path, monkeypatch):
    import datetime as dt
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "FLOW", tmp_path / "flow")
    for name in ("2026-10-11", "2026-10-11", "2026-10-12", "2026-10-13", "2026-10-26"):
        (tmp_path / "flow" / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "flow" / name / "book_1s.parquet").write_bytes(b"x")
    (tmp_path / "flow" / "recorder.lock").write_bytes(b"")
    rh.flow_cleanup(dt.date(2026, 10, 26))
    assert sorted(p.name for p in (tmp_path / "flow").iterdir()) == ["2026-10-12", "2026-10-13", "2026-10-26", "recorder.lock"]
