@echo off
chcp 65001 >nul
title Vivaly BOT
rem Vivaly BOT: one launcher for everything (owner's request 25.10.2026).
rem Starts what is not running yet: restart helper + watchdog, scanner = new AI (port 8800: paper accounts S7/S14/S30,
rem F7/F14/F30 and real trading), market data recorder, panel (port 8790) and opens the panel window.
rem TradeGuard\Start-Vivaly.bat was removed on 30.10.2026: it started the scanner a second time (port 8800 busy error).
rem The old scanner (port 8780) was removed on 26.10.2026.
rem Real trading: entries come back on by themselves only if they were on before (owner 27.10); otherwise «Запустить».
rem Nothing that already runs is stopped or restarted, so it is safe to run it twice.
cd /d "%~dp0TradeGuard"
set "PYW=%~dp0TradeGuard\.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo Не найден Python бота: %PYW%
  pause
  exit /b 1
)
echo Vivaly BOT: запускаю всё, что ещё не запущено...


schtasks /Run /TN "TradeGuard Restart Helper" >nul 2>&1
if errorlevel 1 (echo  - сторож не установлен: один раз запустите TradeGuard\Install-Restart-Helper.bat) else (echo  - сторож и помощник перезапуска: работают)

netstat -ano | findstr /r /c:"127.0.0.1:8800 .*LISTENING" >nul
if errorlevel 1 (
  start "" "%PYW%" -m backend.vivaly
  echo  - сканер: запущен; реальные входы включатся сами, только если были включены до остановки
) else (echo  - сканер: уже работает)

schtasks /Run /TN "TradeGuard-Flow-Recorder" >nul 2>&1
if errorlevel 1 (start "" /b "%PYW%" -m backend.flow_recorder run)
echo  - запись рыночных данных: запущена

start "" "%PYW%" -m backend.panel open
echo  - пульт: открывается
echo.
echo Готово. Это окно закроется само.
timeout /t 6 >nul
