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


def test_watchdog_reports_hung_scanner_and_late_training(tmp_path, monkeypatch):
    import os, time
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "HEALTH", tmp_path / "health.json")
    monkeypatch.setattr(rh, "BACKUPS", tmp_path)
    monkeypatch.setattr(rh, "VIVALY_HOME", tmp_path)
    monkeypatch.setattr(rh, "port_open", lambda port: True)
    old = time.time() - 4 * 3600
    for name in ("status.json", "training.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
        os.utime(tmp_path / name, (old, old))
    dog = rh.Watchdog()
    dog.vivaly_fresh()
    assert dog.state["vivaly_status"].startswith("ВНИМАНИЕ") and dog.state["training"].startswith("ВНИМАНИЕ")
    (tmp_path / "train.lock").write_text("1", encoding="utf-8")       # a training runs now: not late
    (tmp_path / "status.json").write_text("{}", encoding="utf-8")
    dog.vivaly_fresh()
    assert dog.state["vivaly_status"] == "ok" and dog.state["training"] == "ok"
    (tmp_path / "train.lock").unlink()                                 # «Скальп 15» writes scalp_training.json
    dog.vivaly_fresh()
    assert dog.state["training"].startswith("ВНИМАНИЕ")
    (tmp_path / "scalp_training.json").write_text("{}", encoding="utf-8")
    dog.vivaly_fresh()
    assert dog.state["training"] == "ok"


def test_git_sync_runs_hourly_and_logs_only_changes(tmp_path, monkeypatch):
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "HEALTH", tmp_path / "health.json")
    monkeypatch.setattr(rh, "BACKUPS", tmp_path)
    calls = []
    monkeypatch.setattr(rh, "git_sync", lambda: calls.append(1) or "fetch 0; reset 0")
    dog = rh.Watchdog()
    dog.git(); dog.git()
    assert len(calls) == 1
    dog.next_git = 0
    dog.git()
    assert len(calls) == 2
    assert (tmp_path / "restart.log").read_text(encoding="utf-8").count("git_sync") == 1


def test_watchdog_shows_pause_instead_of_late_training(tmp_path, monkeypatch):
    import os, time
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "HEALTH", tmp_path / "health.json")
    monkeypatch.setattr(rh, "BACKUPS", tmp_path)
    monkeypatch.setattr(rh, "VIVALY_HOME", tmp_path)
    monkeypatch.setattr(rh, "port_open", lambda port: True)
    (tmp_path / "status.json").write_text("{}", encoding="utf-8")
    old = time.time() - 6 * 3600
    (tmp_path / "scalp_training.json").write_text("{}", encoding="utf-8")
    os.utime(tmp_path / "scalp_training.json", (old, old))
    (tmp_path / "pause.flag").write_text("paused", encoding="utf-8")    # Pause-Vivaly.bat: no training on purpose
    dog = rh.Watchdog()
    dog.vivaly_fresh()
    assert dog.state["training"].startswith("пауза")
    (tmp_path / "pause.flag").unlink()
    (tmp_path / "train_pause.flag").write_text("paused", encoding="utf-8")    # panel «Пауза обучения» (30.10)
    dog.vivaly_fresh()
    assert dog.state["training"].startswith("пауза обучения")
    (tmp_path / "train_pause.flag").unlink()
    dog.vivaly_fresh()
    assert dog.state["training"].startswith("ВНИМАНИЕ")


def test_backup_skips_claude_worktrees_to_delete_and_research_tmp(tmp_path, monkeypatch):
    bp = _script("backup_project")
    monkeypatch.setattr(bp, "ROOT", tmp_path)
    for rel in (".claude/worktrees/x/a.py", "_to_delete_backtest_2026-10-29/b.csv", "_research/entry_target_tmp/c.npy",
                "_research/feat25_2026-10-29/feat25.py", "TradeGuard/backend/d.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("1", encoding="utf-8")
    got = sorted(r for _, r in bp.files())
    assert got == ["TradeGuard/backend/d.py", "_research/feat25_2026-10-29/feat25.py"]


def test_watchdog_no_longer_starts_flow_recorder(tmp_path, monkeypatch):
    rh = _script("restart_helper")
    monkeypatch.setattr(rh, "LOG", tmp_path / "restart.log")
    monkeypatch.setattr(rh, "HEALTH", tmp_path / "health.json")
    monkeypatch.setattr(rh, "BACKUPS", tmp_path)
    monkeypatch.setattr(rh, "port_open", lambda port: True)
    monkeypatch.setattr(rh.Watchdog, "vivaly_fresh", lambda self: None)
    monkeypatch.setattr(rh.Watchdog, "backup", lambda self: None)
    monkeypatch.setattr(rh.Watchdog, "git", lambda self: None)
    monkeypatch.setattr(rh.Watchdog, "disk", lambda self: {})
    started = []
    monkeypatch.setattr(rh.subprocess, "run", lambda *a, **k: started.append(a))
    monkeypatch.setattr(rh, "spawn", lambda args: started.append(args))
    dog = rh.Watchdog()
    dog.check()
    # owner 30.10: Bybit recorder off, never started again; owner 1.11: the book recorder is the only service it starts
    assert "flow" not in dog.state
    # owner 3.11: plus the full order book recorder; 6.11: plus the book depth recorder and the liquidations / long-short one
    assert [a[0][3] for a in started if a and a[0][:1] == ["schtasks"]] == ["TradeGuard-Book-Recorder", "TradeGuard-Deep-Book", "TradeGuard-Book-Depth", "TradeGuard-Liq-LSR"]
    assert not any("flow_recorder" in " ".join(map(str, a[0])) for a in started)


def test_watchdog_reports_a_book_recorder_that_writes_nothing(tmp_path, monkeypatch):
    """1.11 evening: a held lock is not a recording; the recorder's own status.json must be fresh."""
    import json
    rh = _script("restart_helper")
    st = tmp_path / "status.json"
    monkeypatch.setattr(rh, "BOOK_STATUS", st)
    now = 1_800_000_000.0
    assert "нет её отчёта" in rh.book_state(now)
    st.write_text(json.dumps(dict(t=now - 5, last_write=now - 8, coins=100, fresh_books=97)), encoding="utf-8")
    assert rh.book_state(now) == "ok"
    st.write_text(json.dumps(dict(t=now - 5, last_write=now - 900, coins=100, fresh_books=0)), encoding="utf-8")
    assert "ничего не пишет 15 мин" in rh.book_state(now)
    st.write_text(json.dumps(dict(t=now - 1200, last_write=now - 1200, coins=100, fresh_books=97)), encoding="utf-8")
    assert "не обновляла отчёт 20 мин" in rh.book_state(now)
    st.write_text(json.dumps(dict(t=now - 5, last_write=now - 5, coins=100, fresh_books=50)), encoding="utf-8")
    assert "50 из 100" in rh.book_state(now)
    st.write_text(json.dumps(dict(t=now - 5, paused=now - 60, disk_free_gb=12.0)), encoding="utf-8")
    assert "паузе" in rh.book_state(now)
    # 4.11: the recorder says why it paused (recordings folder on E: missing)
    st.write_text(json.dumps(dict(t=now - 5, paused=now - 60, paused_reason="нет папки записей E:\\VivaBook")), encoding="utf-8")
    assert "нет папки записей" in rh.book_state(now)
    # 3.11: the full book recorder is checked from its own status.json
    deep = tmp_path / "deep.json"
    deep.write_text(json.dumps(dict(t=now - 5, last_write=now - 5, coins=25, fresh_books=25)), encoding="utf-8")
    assert rh.book_state(now, deep) == "ok"
