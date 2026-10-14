"""Restart helper: lets Claude restart the PAPER bots by dropping a flag file.

Runs hidden (pythonw) at Windows logon. Every 15 s it looks into data/control/:
  multi_market.restart  -> scripts/restart_multi_market.ps1 -Yes  (all its safety checks stay: no restart while
                           real trading is armed / a real position or order is open)
  capitulation.restart  -> stops the capitulation bot process and starts it again
The flag is deleted before acting; the outcome is appended to data/control/restart.log.
Nothing else can be triggered: unknown files are ignored.
"""
import datetime as dt
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTRL = ROOT / "data" / "control"
LOG = CTRL / "restart.log"
NOWIN = 0x08000000  # CREATE_NO_WINDOW
PS = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"]

CAPIT = ("$p = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
         "$_.CommandLine -like '*backend.capitulation run*' }; $p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; "
         "Start-Sleep 5; schtasks /Query /TN 'TradeGuard Capitulation PAPER' *> $null; "
         "if ($LASTEXITCODE -eq 0) { schtasks /Run /TN 'TradeGuard Capitulation PAPER' | Out-Null } "
         "else { Start-Process -FilePath '" + str(ROOT / ".venv" / "Scripts" / "pythonw.exe") +
         "' -ArgumentList '-m','backend.capitulation','run' -WorkingDirectory '" + str(ROOT) + "' -WindowStyle Hidden }; "
         "Write-Output ('stopped ' + @($p).Count + ', started')")

JOBS = {
    "multi_market.restart": PS + ["-File", str(ROOT / "scripts" / "restart_multi_market.ps1"), "-Yes"],
    "capitulation.restart": PS + ["-Command", CAPIT],
}


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def main() -> None:
    CTRL.mkdir(parents=True, exist_ok=True)
    log("helper started")
    while True:
        for name, cmd in JOBS.items():
            flag = CTRL / name
            if flag.exists():
                try:
                    flag.unlink()
                    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180, creationflags=NOWIN)
                    out = " ".join((r.stdout + " " + r.stderr).split())[:400]
                    log(f"{name}: exit {r.returncode} {out}")
                except Exception as e:  # never die: keep serving later requests
                    log(f"{name}: ERROR {type(e).__name__}: {e}")
        time.sleep(15)


if __name__ == "__main__":
    main()
