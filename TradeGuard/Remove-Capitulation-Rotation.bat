@echo off
rem One-time: removes the Capitulation and Rotation PAPER bots from this PC (owner's decision 25.10.2026).
rem Their code stays on GitHub (branch archive/capitulation-rotation). Then reinstalls the restart helper
rem so its watchdog stops starting Capitulation and starts watching the new AI bot instead.
cd /d "%~dp0"
echo Stopping the Capitulation bot...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and ($_.CommandLine -like '*backend.capitulation*' -or $_.CommandLine -like '*backend.rotation*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Removing their Windows tasks...
schtasks /Delete /TN "TradeGuard Capitulation PAPER" /F
schtasks /Delete /TN "TradeGuard Rotation PAPER" /F
timeout /t 3 /nobreak >nul
echo Deleting their code, data and shortcuts...
rmdir /s /q "backend\capitulation"
rmdir /s /q "backend\rotation"
rmdir /s /q "data\capitulation"
rmdir /s /q "data\rotation"
del /q "Capitulation-Bot.bat" "Capitulation-Check.bat" "Restart-Capitulation.bat" "Rotation-Paper.bat" "Rotation-Update.cmd"
del /q "scripts\install_capitulation_task.ps1" "scripts\install_rotation_task.ps1"
del /q "tests\test_capitulation.py" "tests\test_rotation.py" "docs\CAPITULATION_BOT.md" "docs\ROTATION_PAPER.md" "backend\panel\report_sort.js"
echo Reinstalling the restart helper...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_restart_helper.ps1"
echo.
echo Done. Now run Restart-Panel.bat. This file can be deleted.
pause
