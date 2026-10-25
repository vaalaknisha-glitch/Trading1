@echo off
rem New AI bot (PAPER, port 8800). Panel tab "AI" or http://127.0.0.1:8800
cd /d "%~dp0"
start "" /normal ".venv\Scripts\pythonw.exe" -m backend.vivaly
