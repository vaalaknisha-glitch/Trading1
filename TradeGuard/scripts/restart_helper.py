"""Restart helper: lets Claude run a short whitelist of PAPER-bot actions by dropping a flag file.

Runs hidden (pythonw) at Windows logon. Every 15 s it looks into data/control/:
  multi_market.restart  -> scripts/restart_multi_market.ps1 -Yes  (all its safety checks stay: no restart while
                           real trading is armed / a real position or order is open)
  multi_market.stop     -> scripts/stop_multi_market.ps1          (same safety checks, nothing started afterwards)
  multi_market.start    -> starts the scanner unless port 8780 is already taken
  capitulation.restart  -> stops the capitulation bot process and starts it again
  rotation.update       -> Rotation-Update.cmd (the same daily PAPER recalculation as the 03:20 task)
The flag is deleted before acting; the outcome is appended to data/control/restart.log.
Nothing else can be triggered: unknown files are ignored.
"""
import datetime as dt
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
PS = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"]
PYW = str(ROOT / ".venv" / "Scripts" / "pythonw.exe")

CAPIT = ("$p = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
         "$_.CommandLine -like '*backend.capitulation run*' }; $p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; "
         "Start-Sleep 5; schtasks /Query /TN 'TradeGuard Capitulation PAPER' *> $null; "
         "if ($LASTEXITCODE -eq 0) { schtasks /Run /TN 'TradeGuard Capitulation PAPER' | Out-Null } "
         "else { Start-Process -FilePath '" + PYW +
         "' -ArgumentList '-m','backend.capitulation','run' -WorkingDirectory '" + str(ROOT) + "' -WindowStyle Hidden }; "
         "Write-Output ('stopped ' + @($p).Count + ', started')")


def start_scanner() -> str:
    with socket.socket() as s:
        s.settimeout(2)
        if s.connect_ex(("127.0.0.1", 8780)) == 0:
            return "already running (port 8780 busy), nothing started"
    p = subprocess.Popen([PYW, "-m", "backend.multi_market"], cwd=ROOT, creationflags=DETACHED | NOWIN, close_fds=True)
    return f"started pid {p.pid}"


JOBS = {
    "multi_market.restart": (PS + ["-File", str(ROOT / "scripts" / "restart_multi_market.ps1"), "-Yes"], 180),
    "multi_market.stop": (PS + ["-File", str(ROOT / "scripts" / "stop_multi_market.ps1")], 180),
    "multi_market.start": (start_scanner, 0),
    "capitulation.restart": (PS + ["-Command", CAPIT], 180),
    "rotation.update": (["cmd.exe", "/c", str(ROOT / "Rotation-Update.cmd")], 1800),
}


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def run(name: str) -> None:
    cmd, timeout = JOBS[name]
    if callable(cmd):
        log(f"{name}: {cmd()}")
        return
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, creationflags=NOWIN)
    out = " ".join((r.stdout + " " + r.stderr).split())[:400]
    log(f"{name}: exit {r.returncode} {out}")


def main() -> None:
    CTRL.mkdir(parents=True, exist_ok=True)
    log(f"helper started, actions: {', '.join(JOBS)}")
    while True:
        for name in JOBS:
            flag = CTRL / name
            if flag.exists():
                try:
                    flag.unlink()
                    run(name)
                except Exception as e:  # never die: keep serving later requests
                    log(f"{name}: ERROR {type(e).__name__}: {e}")
        time.sleep(15)


if __name__ == "__main__":
    main()
