@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.rotation update --open
".venv\Scripts\python.exe" -m backend.rotation --profile compact update --open
pause
