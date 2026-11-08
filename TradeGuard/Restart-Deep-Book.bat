@echo off
rem Restart the deep order book recorder (backend.vivaly.deep_book): stops the python process that runs it, then starts it again.
rem Needed once after an update of deep_book.py (8.11.2026: it now feeds the bot with per-second book rows for the strategy on account C).
cd /d "%~dp0"
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*backend.vivaly.deep_book*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
timeout /t 3 /nobreak >nul
start "" /normal ".venv\Scripts\pythonw.exe" -m backend.vivaly.deep_book
echo Deep book recorder restarted.
