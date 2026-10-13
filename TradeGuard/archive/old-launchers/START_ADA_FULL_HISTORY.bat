@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.ada_bot.sequence_learning.full_view
if errorlevel 1 pause
