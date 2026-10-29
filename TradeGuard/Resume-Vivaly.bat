@echo off
chcp 65001 >nul
rem Resume the new AI bot after Pause-Vivaly.bat: deletes data\vivaly\pause.flag; training and entries come back within a minute.
cd /d "%~dp0"
del /q "data\vivaly\pause.flag" 2>nul
echo Vivaly: пауза снята, обучение и сделки вернутся в течение минуты.
timeout /t 5 >nul
