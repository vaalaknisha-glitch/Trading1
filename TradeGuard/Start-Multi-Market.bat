@echo off
cd /d "%~dp0"
start "" /normal ".venv\Scripts\pythonw.exe" -m backend.multi_market
