@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.ada_bot.night_search --stop
echo Pause requested. The current operation will finish and save its checkpoint.
pause
