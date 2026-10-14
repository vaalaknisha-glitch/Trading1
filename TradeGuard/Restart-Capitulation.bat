@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Перезапуск бота "Капитуляция"...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*backend.capitulation run*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('Stopped old bot process ' + $_.ProcessId) }"
timeout /t 5 >nul
schtasks /Query /TN "TradeGuard Capitulation PAPER" >nul 2>&1
if %errorlevel%==0 (
  schtasks /Run /TN "TradeGuard Capitulation PAPER" >nul
) else (
  start "" /b ".venv\Scripts\pythonw.exe" -m backend.capitulation run
)
echo Бот запущен заново. Окно закроется через 10 секунд.
timeout /t 10 >nul
