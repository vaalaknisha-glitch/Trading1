"""Restart helper: lets Claude run a short whitelist of PAPER-bot actions by dropping a flag file.

Runs hidden (pythonw) at Windows logon. Every 15 s it looks into data/control/:
  vivaly.restart        -> stops the new AI bot (port 8800) and starts it again (real entries come back on by themselves
                           only if they were on before the restart, owner 27.10)
The flag is deleted before acting; the outcome is appended to data/control/restart.log (over 5 MB -> restart.log.1).
Nothing else can be triggered: unknown files are ignored.

Watchdog (owner's decision 15.10.2026), every 2 minutes; writes data/control/health.json, logs only changes:
  - panel server (port 8790) down -> started (read-only viewer).
  - new AI bot (port 8800) down on two checks in a row -> started (real entries back on only if they were on before).
  - new AI bot answers but its status.json is older than 10 min, or no training finished for 4 h while none runs
    -> log line only (nothing is restarted: the owner decides). While Pause-Vivaly.bat holds data/vivaly/pause.flag
    training is off on purpose: shown as «пауза», no warning (30.10.2026).
  - Bybit flow recorder: switched off 30.10.2026 and removed with its recordings 1.11.2026 (owner: the bot trades Binance).
  - per-second order book recorder (owner 1.11.2026): not running -> started; running -> its status.json must be
    fresh (rows written in the last 5 min, fresh books for 80 % of the coins), else a warning in health.json. A recorder
    with nothing written for 10 min ends itself, so the next check starts it again.
  - full order book recorder (owner 3.11.2026, backend/vivaly/deep_book.py, 4.11: 37 fixed + 13 dynamic coins): the same way, «deep» in health.json.
  - book depth ±0.2…5 % of every bot coin every 30 s (owner 6.11.2026, backend/vivaly/book_depth.py): the same way, «depth».
  - liquidations of all coins + top-trader / global long-short of all USDT-M coins (owner 6.11.2026 22:40 PC,
    backend/vivaly/liq_lsr.py): the same way, «liq»; also a warning when the liquidations stream is down for 5 min.
  - at most 3 automatic starts per service per hour.
  - free disk space < 30 GB -> log line.
  - once a day after 04:00 -> scripts/backup_project.py (zip without large databases, last 5 kept).
  - every hour, if the C:/Trading folder is a git copy (Setup-Git.bat), git learns the current GitHub version (fetch +
    reset --mixed: files on disk are never changed, only git's index), so differences between this PC and GitHub are
    visible the same day (27.10: it was daily, so `git status` listed every PR merged since 04:00). Logged on change.
The old scanner (port 8780, backend.multi_market) was removed on 26.10.2026.
Bots are started with CREATE_BREAKAWAY_FROM_JOB when Windows allows it: stopping the helper's task does not kill them.
"""
import datetime as dt
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

SELF = Path(__file__).resolve()
ROOT = SELF.parents[1]
CTRL = ROOT / "data" / "control"
LOG = CTRL / "restart.log"
NOWIN = 0x08000000  # CREATE_NO_WINDOW
DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
BREAKAWAY = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB: leave the scheduled task's job
LOG_MAX = 5 * 1024 * 1024
BACKUPS = ROOT.parent / "_backups"  # same folder as scripts/backup_project.py
PS = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"]
PYW = str(ROOT / ".venv" / "Scripts" / "pythonw.exe")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

VIVALY = ("$p = Get-NetTCPConnection -LocalPort 8800 -State Listen -ErrorAction SilentlyContinue | "
          "Select-Object -ExpandProperty OwningProcess -Unique; $p | ForEach-Object { Stop-Process -Id $_ -Force }; "
          "Write-Output ('stopped ' + @($p).Count)")


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def spawn(args: list[str]) -> subprocess.Popen:
    """Starts a bot detached and, if the job allows it, outside the helper's job (else access denied -> plain start)."""
    try:
        return subprocess.Popen(args, cwd=ROOT, creationflags=DETACHED | NOWIN | BREAKAWAY, close_fds=True)
    except OSError:
        return subprocess.Popen(args, cwd=ROOT, creationflags=DETACHED | NOWIN, close_fds=True)


def start_vivaly() -> str:
    if port_open(8800):
        return "already running (port 8800 busy), nothing started"
    p = spawn([PYW, "-m", "backend.vivaly"])
    return f"started pid {p.pid}"


JOBS = {
    "vivaly.restart": (PS + ["-Command", VIVALY], 60),
}


def log(msg: str) -> None:
    try:
        if LOG.stat().st_size > LOG_MAX:
            os.replace(LOG, LOG.with_name("restart.log.1"))
    except OSError:
        pass
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def run(name: str) -> None:
    cmd, timeout = JOBS[name]
    if callable(cmd):
        log(f"{name}: {cmd()}")
        return
    # PowerShell writes in the OEM code page (cp866); never fail on an odd byte
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, encoding="cp866", errors="replace", timeout=timeout,
                       creationflags=NOWIN)
    out = " ".join((r.stdout + " " + r.stderr).split())[:400]
    log(f"{name}: exit {r.returncode} {out}")
    if name == "vivaly.restart":
        time.sleep(3)
        log(f"{name}: {start_vivaly()}")


# ---------------- watchdog ----------------
WATCH_EVERY = 120
DISK_MIN_GB = 30
BACKUP_AFTER_HOUR = 4
HEALTH = CTRL / "health.json"
VIVALY_HOME = ROOT / "data" / "vivaly"
STATUS_STALE_S = 600         # vivaly rewrites status.json every few seconds
TRAIN_STALE_S = 4 * 3600     # training every hour (owner 29.10): 4 h without a finished one (and none running) is worth a look
CONTRA_STALE_S = 26 * 3600   # «Контр-пробой» (1.11): the evaluator trains once a day
GIT_EVERY_S = 3600
SERVICES: dict[str, tuple[Path, str, str]] = {  # name: (lock file held by the running bot, Windows task, module)
    # per-second order book of the bot's coins (owner 1.11.2026, research only): backend/vivaly/book_recorder.py
    "book": (ROOT / "data" / "vivaly" / "book" / "recorder.lock", "TradeGuard-Book-Recorder", "backend.vivaly.book_recorder"),
    # full order book (owner 3.11.2026, research only: big resting orders; 4.11: 50 coins ±15 %): backend/vivaly/deep_book.py
    # 4.11: the lock and status.json stay on C even when the day files go to E:\VivaBook (data/vivaly/recordings.json)
    "deep": (ROOT / "data" / "vivaly" / "deep_book" / "recorder.lock", "TradeGuard-Deep-Book", "backend.vivaly.deep_book"),
    # book depth ±0.2…5 % of every bot coin every 30 s, archive bookDepth format (owner 6.11.2026): backend/vivaly/book_depth.py
    "depth": (ROOT / "data" / "vivaly" / "book_depth" / "recorder.lock", "TradeGuard-Book-Depth", "backend.vivaly.book_depth"),
    # liquidations of all coins + top-trader / global long-short of all USDT-M coins every 5 min (owner 6.11.2026 22:40 PC)
    "liq": (ROOT / "data" / "vivaly" / "liq_lsr" / "recorder.lock", "TradeGuard-Liq-LSR", "backend.vivaly.liq_lsr"),
}
# The Bybit flow recorder ("flow") was here; owner 30.10.2026 switched it off, 1.11.2026 removed it (the bot trades Binance).
BOOK_STATUS = ROOT / "data" / "vivaly" / "book" / "status.json"
DEEP_STATUS = ROOT / "data" / "vivaly" / "deep_book" / "status.json"
DEPTH_STATUS = ROOT / "data" / "vivaly" / "book_depth" / "status.json"
LIQ_STATUS = ROOT / "data" / "vivaly" / "liq_lsr" / "status.json"
STATUS_OF = {"book": "BOOK_STATUS", "deep": "DEEP_STATUS", "depth": "DEPTH_STATUS", "liq": "LIQ_STATUS"}   # looked up when used (tests patch them)
BOOK_STALE_S = 300           # the recorder rewrites status.json every 10 s and writes rows every 10 s


def book_state(now: float | None = None, path: Path | None = None) -> str:
    """«ok» or a warning from the recorder's own status.json (1.11 evening: a running process is not yet a recording).
    `path`: another recorder's status.json (3.11: the full book recorder, DEEP_STATUS)."""
    now = time.time() if now is None else now
    try:
        st = json.loads((path or BOOK_STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "ВНИМАНИЕ: запись стакана запущена, но нет её отчёта status.json"
    if st.get("paused"):
        # 4.11: the reason comes from the recorder (missing recordings folder on E:, broken recordings.json, low disk)
        why = st.get("paused_reason") or f"мало места на диске ({st.get('disk_free_gb')} ГБ)"
        return f"ВНИМАНИЕ: запись стакана на паузе: {why}"
    age = now - float(st.get("t") or 0)
    if age > BOOK_STALE_S:
        return f"ВНИМАНИЕ: запись стакана не обновляла отчёт {age / 60:.0f} мин (зависла?)"
    idle = now - float(st.get("last_write") or st.get("t") or 0)
    if idle > BOOK_STALE_S:
        return f"ВНИМАНИЕ: запись стакана ничего не пишет {idle / 60:.0f} мин (нет связи с биржей?)"
    coins, fresh = int(st.get("coins") or 0), int(st.get("fresh_books") or 0)
    if coins and fresh < coins * 0.8:
        return f"ВНИМАНИЕ: свежий стакан только у {fresh} из {coins} монет"
    return "ok"


def liq_state(now: float | None = None, path: Path | None = None) -> str:
    """«ok» or a warning from the liquidations / long-short recorder's status.json (owner 6.11.2026)."""
    now = time.time() if now is None else now
    try:
        st = json.loads((path or LIQ_STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "ВНИМАНИЕ: запись ликвидаций запущена, но нет её отчёта status.json"
    if st.get("paused"):
        return f"ВНИМАНИЕ: запись ликвидаций на паузе: {st.get('paused_reason') or 'мало места на диске'}"
    age = now - float(st.get("t") or 0)
    if age > BOOK_STALE_S:
        return f"ВНИМАНИЕ: запись ликвидаций не обновляла отчёт {age / 60:.0f} мин (зависла?)"
    idle = now - float(st.get("last_write") or st.get("t") or 0)
    if idle > BOOK_STALE_S:
        return f"ВНИМАНИЕ: запись ликвидаций ничего не пишет {idle / 60:.0f} мин (нет связи с биржей?)"
    if st.get("liq_ws") != "LIVE" and now - float(st.get("liq_ws_since") or now) > BOOK_STALE_S:
        return "ВНИМАНИЕ: поток ликвидаций Binance не подключён больше 5 мин"
    return "ok"


def lock_free(path: Path) -> bool:
    """True only when nobody holds the bot's lock (the bot is not running). Probes byte 0 like the bots do."""
    if not path.exists():
        return True
    try:
        import msvcrt
        with path.open("a+b") as f:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return False
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            return True
    except Exception:
        return False  # cannot tell: do nothing


def git_sync() -> str | None:
    if not (ROOT.parent / ".git").is_dir():
        return None
    git = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}  # never pop up a login window
    out = []
    for args in (["fetch", "-q", "origin", "main"], ["reset", "-q", "--mixed", "origin/main"]):
        r = subprocess.run([git, *args], cwd=ROOT.parent, capture_output=True, encoding="utf-8", errors="replace",
                           env=env, timeout=120, creationflags=NOWIN)
        out.append(f"{args[0]} {r.returncode}")
        if r.returncode:
            out.append(" ".join(r.stderr.split())[:200])
            break
    return "; ".join(out)


class Watchdog:
    def __init__(self) -> None:
        self.state: dict = {}
        self.vivaly_down = 0
        self.starts: dict[str, list[float]] = {}
        self.next_git = 0.0
        try:
            self.last_backup = json.loads(HEALTH.read_text(encoding="utf-8")).get("last_backup_date")
        except Exception:
            self.last_backup = None
        # health.json lost or old: the newest Trading_backup_YYYY-MM-DD_HHMM.zip tells the date
        zips = sorted(BACKUPS.glob("Trading_backup_????-??-??_*.zip"))
        self.last_backup = max(filter(None, [self.last_backup, zips[-1].name[15:25] if zips else None]), default=None)

    def note(self, key: str, value: str) -> None:
        if self.state.get(key) != value:
            log(f"watchdog: {key} {value}")
        self.state[key] = value

    def may_start(self, name: str) -> bool:
        now = time.time()
        recent = [t for t in self.starts.get(name, []) if now - t < 3600]
        self.starts[name] = recent
        if len(recent) >= 3:
            self.note(name, "keeps stopping: 3 automatic starts in the last hour, waiting")
            return False
        recent.append(now)
        return True

    def panel(self) -> None:
        if port_open(8790):
            self.note("panel", "ok")
            return
        if self.may_start("panel"):
            p = spawn([PYW, "-m", "backend.panel", "serve"])
            log(f"watchdog: panel server was down, started pid {p.pid}")
            self.state["panel"] = "started by watchdog"

    def vivaly(self) -> None:
        if port_open(8800):
            self.vivaly_down = 0
            self.note("vivaly", "ok")
            return
        self.vivaly_down += 1
        if self.vivaly_down < 2:  # it may be restarting right now
            return
        if self.may_start("vivaly"):
            self.vivaly_down = 0
            log(f"watchdog: vivaly was down, {start_vivaly()}")
            self.state["vivaly"] = "started by watchdog"

    def vivaly_fresh(self) -> None:
        """Port open is not enough: a hung bot keeps the port. Report-only, nothing is restarted."""
        if not port_open(8800):
            return
        now = time.time()
        try:
            age = now - (VIVALY_HOME / "status.json").stat().st_mtime
        except OSError:
            age = None
        self.note("vivaly_status", "ok" if age is not None and age < STATUS_STALE_S else
                  f"ВНИМАНИЕ: сканер не обновлял свой статус {'?' if age is None else round(age / 60)} мин (завис?)")
        # «Скальп 15» (28.10) writes scalp_training.json, the old goals training.json: the newest finished one counts.
        # «Контр-пробой» (1.11) trains its evaluator once a day → contra_training.json, stale only after 26 h
        reports = {f.name: f.stat().st_mtime for f in (VIVALY_HOME / "training.json", VIVALY_HOME / "scalp_training.json",
                                                      VIVALY_HOME / "contra_training.json") if f.exists()}
        if not reports:
            return  # no training yet (fresh install)
        newest = max(reports, key=reports.get)
        done = now - reports[newest]
        stale_s = CONTRA_STALE_S if newest == "contra_training.json" else TRAIN_STALE_S
        if (VIVALY_HOME / "pause.flag").exists():     # Pause-Vivaly.bat: no training on purpose
            self.note("training", "пауза (Pause-Vivaly.bat): обучение и новые сделки выключены")
        elif (VIVALY_HOME / "train_pause.flag").exists():     # panel «Пауза обучения» (30.10): trading goes on
            self.note("training", "пауза обучения (кнопка в пульте): сделки идут, обучение выключено")
        elif (VIVALY_HOME / "ai_off.flag").exists():     # owner 3.11: «1 к 3» conserved, only the rule trades
            self.note("training", "ok")
        elif (VIVALY_HOME / "train.lock").exists():
            self.note("training", "ok")
        else:
            self.note("training", "ok" if done < stale_s else f"ВНИМАНИЕ: обучение не завершалось {done / 3600:.1f} ч")

    def git(self) -> None:
        if time.time() < self.next_git:
            return
        self.next_git = time.time() + GIT_EVERY_S
        out = git_sync()
        if out is not None:
            self.note("git_sync", out)

    def service(self, name: str) -> None:
        lock, task, module = SERVICES[name]
        if not lock_free(lock):
            state = liq_state if name == "liq" else book_state
            self.note(name, state(path=globals()[STATUS_OF[name]]) if name in STATUS_OF else "ok")
            return
        if not self.may_start(name):
            return
        r = subprocess.run(["schtasks", "/Run", "/TN", task], capture_output=True, encoding="cp866", errors="replace",
                           timeout=30, creationflags=NOWIN)
        if r.returncode == 0:
            how = f"task '{task}' started"
        else:
            p = spawn([PYW, "-m", module, "run"])
            how = f"started pid {p.pid}"
        log(f"watchdog: {name} was not running, {how}")
        self.state[name] = "started by watchdog"

    def disk(self) -> dict:
        free = shutil.disk_usage(ROOT).free / 1e9
        self.note("disk", "ok" if free >= DISK_MIN_GB else f"LOW: {free:.0f} GB free")
        return {"disk_free_gb": round(free, 1)}

    def backup(self) -> None:
        today = dt.date.today().isoformat()
        if self.last_backup == today or dt.datetime.now().hour < BACKUP_AFTER_HOUR:
            return
        self.last_backup = today
        r = subprocess.run([PY, str(ROOT / "scripts" / "backup_project.py")], cwd=ROOT, capture_output=True,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                           timeout=1800, creationflags=NOWIN)
        out = " ".join((r.stdout + " " + r.stderr).split())[:300]
        log(f"watchdog: daily backup exit {r.returncode} {out}")

    def check(self) -> None:
        extra = {}
        steps = [("panel", self.panel),
                 ("vivaly", self.vivaly), ("vivaly_fresh", self.vivaly_fresh),
                 *[(name, lambda name=name: self.service(name)) for name in SERVICES],
                 ("backup", self.backup), ("git", self.git)]
        for name, step in steps:
            try:
                step()
            except Exception as e:  # never die: one broken check must not stop the others
                log(f"watchdog: {name} ERROR {type(e).__name__}: {e}")
        try:
            extra = self.disk()
        except Exception as e:
            log(f"watchdog: disk ERROR {type(e).__name__}: {e}")
        health = {"checked": dt.datetime.now().isoformat(timespec="seconds"), **self.state, **extra,
                  "last_backup_date": self.last_backup}
        tmp = HEALTH.with_suffix(".tmp")
        tmp.write_text(json.dumps(health, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, HEALTH)


def main() -> None:
    CTRL.mkdir(parents=True, exist_ok=True)
    log(f"helper started, actions: {', '.join(JOBS)}; watchdog every {WATCH_EVERY} s")
    dog = Watchdog()
    next_check = time.time() + 30
    while True:
        for name in JOBS:
            flag = CTRL / name
            if flag.exists():
                try:
                    flag.unlink()
                    run(name)
                except Exception as e:  # never die: keep serving later requests
                    log(f"{name}: ERROR {type(e).__name__}: {e}")
        if time.time() >= next_check:
            try:
                dog.check()
            except Exception as e:
                log(f"watchdog: ERROR {type(e).__name__}: {e}")
            next_check = time.time() + WATCH_EVERY
        time.sleep(15)


if __name__ == "__main__":
    main()
