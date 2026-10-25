@echo off
rem Restart the new AI bot (port 8800): stops only the process listening on 127.0.0.1:8800, then starts it again.
cd /d "%~dp0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"127.0.0.1:8800 .*LISTENING"') do taskkill /PID %%p /F
timeout /t 3 /nobreak >nul
start "" /normal ".venv\Scripts\pythonw.exe" -m backend.vivaly
