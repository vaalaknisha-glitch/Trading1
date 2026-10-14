@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Сканер: 40 монет (оборот от 10 млн USDT за сутки), до 8 позиций одновременно.
".venv\Scripts\python.exe" scripts\set_scanner.py watch_count=40 max_positions=8
if errorlevel 1 (pause & exit /b 1)
echo.
echo Сейчас будет перезапуск сканера. Когда попросит - напечатай RESTART и нажми Enter.
call "%~dp0Restart-Multi-Market.cmd"
pause
