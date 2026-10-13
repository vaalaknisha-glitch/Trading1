@echo off
cd /d "%~dp0"
if not exist data\capitulation mkdir data\capitulation
".venv\Scripts\python.exe" -m backend.capitulation report >nul 2>&1
start "" /b ".venv\Scripts\pythonw.exe" -m backend.capitulation run
timeout /t 3 >nul
start "" "data\capitulation\report.html"
