@echo off
rem Restart the bot panel (port 8790) so it picks up new code. Stops only the process listening on 127.0.0.1:8790.
cd /d "%~dp0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"127.0.0.1:8790 .*LISTENING"') do taskkill /PID %%p /F
timeout /t 2 /nobreak >nul
start "" ".venv\Scripts\pythonw.exe" -m backend.panel open
