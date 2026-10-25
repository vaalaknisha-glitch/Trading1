@echo off
rem Conserves the old scanner AI (owner OK 26.10.2026): stops the old scanner with its usual safety checks,
rem archives its trades and summaries to data\old_ai_archive, deletes sequential_entry (~14 GB) and the old
rem training rows in state.sqlite, then compacts it. Models, trades and live.sqlite are kept.
cd /d "%~dp0"
echo Stopping the old scanner...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\stop_multi_market.ps1"
if errorlevel 1 (
  echo The old scanner was NOT stopped: nothing was changed. Press Stop in old real trading first.
  pause
  exit /b 1
)
timeout /t 5 /nobreak >nul
".venv\Scripts\python.exe" "scripts\conserve_old_ai.py"
echo.
echo Finished. Log: data\control\conserve_old_ai.log
pause
