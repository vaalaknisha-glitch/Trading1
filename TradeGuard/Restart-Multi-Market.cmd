@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\restart_multi_market.ps1"
if errorlevel 1 pause
