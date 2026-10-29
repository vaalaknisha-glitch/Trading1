@echo off
rem Resume the new AI bot after Pause-Vivaly.bat: deletes data\vivaly\pause.flag; training and entries come back within a minute.
cd /d "%~dp0"
del /q "data\vivaly\pause.flag" 2>nul
echo Vivaly: pauza snyata, obuchenie i sdelki vernutsya v techenie minuty.
timeout /t 5 >nul
