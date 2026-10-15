@echo off
cd /d "%~dp0"
if exist data\control\scanner.disabled del data\control\scanner.disabled
start "" /normal ".venv\Scripts\pythonw.exe" -m backend.multi_market
