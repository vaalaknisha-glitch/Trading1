@echo off
cd /d "%~dp0"
start "TradeGuard" ".venv\Scripts\pythonw.exe" -m backend.ada_bot.desktop
