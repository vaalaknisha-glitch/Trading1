@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Перезапуск записи рыночных данных Bybit (поток сделок и стакан)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*backend.flow_recorder run*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('Stopped old recorder process ' + $_.ProcessId) }"
timeout /t 5 >nul
schtasks /Query /TN "TradeGuard-Flow-Recorder" >nul 2>&1
if %errorlevel%==0 (
  schtasks /Run /TN "TradeGuard-Flow-Recorder" >nul
) else (
  start "" /b ".venv\Scripts\pythonw.exe" -m backend.flow_recorder run
)
echo Запись запущена заново. Окно закроется через 10 секунд.
timeout /t 10 >nul
