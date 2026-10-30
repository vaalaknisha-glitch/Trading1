@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Owner 30.10.2026: the recorder is switched off (the bot never used it); this file turns it on by hand, the watchdog no longer keeps it alive.
echo Запись рыночных данных Bybit (поток сделок и стакан): включаю вручную...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*backend.flow_recorder run*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('Stopped old recorder process ' + $_.ProcessId) }"
timeout /t 5 >nul
rem Started directly: its Windows task is disabled since 30.10.2026, schtasks /Run would refuse.
start "" /b ".venv\Scripts\pythonw.exe" -m backend.flow_recorder run
echo Запись запущена заново. Окно закроется через 10 секунд.
timeout /t 10 >nul
