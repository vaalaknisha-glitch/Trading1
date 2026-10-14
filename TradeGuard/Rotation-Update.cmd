@echo off
cd /d "%~dp0"
if not exist data\rotation mkdir data\rotation
".venv\Scripts\python.exe" -m backend.rotation update >> data\rotation\update.log 2>&1
".venv\Scripts\python.exe" -m backend.rotation --profile compact30 update >> data\rotation\update.log 2>&1
