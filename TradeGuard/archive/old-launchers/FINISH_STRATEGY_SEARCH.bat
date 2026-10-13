@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.ada_bot.evolution.runner --finish
pause
