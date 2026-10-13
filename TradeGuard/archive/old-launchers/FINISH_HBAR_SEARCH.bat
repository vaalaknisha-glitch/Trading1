@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.ada_bot.cross_market --finish
