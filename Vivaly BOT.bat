@echo off
chcp 65001 >nul
title Vivaly BOT
rem Vivaly BOT: one launcher for everything (owner's request 25.10.2026).
rem Starts what is not running yet: restart helper + watchdog, real-trading module (port 8780), scanner = new AI
rem (port 8800, PAPER), market data recorder, panel (port 8790) and opens the panel window.
rem Real trading always starts OFF: new real trades only after the owner presses «Запустить» in the panel.
rem Nothing that already runs is stopped or restarted, so it is safe to run it twice.
cd /d "%~dp0TradeGuard"
set "PYW=%~dp0TradeGuard\.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo Не найден Python бота: %PYW%
  pause
  exit /b 1
)
echo Vivaly BOT: запускаю всё, что ещё не запущено...

rem Desktop shortcut "Vivaly BOT" (owner 25.10): created once, if missing
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $l=Join-Path $d 'Vivaly BOT.lnk'; if(-not (Test-Path $l)){ $s=(New-Object -ComObject WScript.Shell).CreateShortcut($l); $s.TargetPath='%~f0'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%SystemRoot%\System32\imageres.dll,109'; $s.Description='Vivaly BOT'; $s.Save(); Write-Output ' - desktop shortcut Vivaly BOT created' }"

schtasks /Run /TN "TradeGuard Restart Helper" >nul 2>&1
if errorlevel 1 (echo  - сторож не установлен: один раз запустите TradeGuard\Install-Restart-Helper.bat) else (echo  - сторож и помощник перезапуска: работают)

netstat -ano | findstr /r /c:"127.0.0.1:8780 .*LISTENING" >nul
if errorlevel 1 (
  if exist data\control\scanner.disabled del data\control\scanner.disabled
  start "" "%PYW%" -m backend.multi_market
  echo  - модуль реальной торговли: запущен, реальная торговля ВЫКЛЮЧЕНА до кнопки «Запустить»
) else (echo  - модуль реальной торговли: уже работает)

netstat -ano | findstr /r /c:"127.0.0.1:8800 .*LISTENING" >nul
if errorlevel 1 (
  start "" "%PYW%" -m backend.vivaly
  echo  - сканер: запущен
) else (echo  - сканер: уже работает)

schtasks /Run /TN "TradeGuard-Flow-Recorder" >nul 2>&1
if errorlevel 1 (start "" /b "%PYW%" -m backend.flow_recorder run)
echo  - запись рыночных данных: запущена

start "" "%PYW%" -m backend.panel open
echo  - пульт: открывается
echo.
echo Готово. Это окно закроется само.
timeout /t 6 >nul
