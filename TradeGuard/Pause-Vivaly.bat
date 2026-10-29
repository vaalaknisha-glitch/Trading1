@echo off
rem Pause the new AI bot (owner 29.10): no training and no new trades while data\vivaly\pause.flag exists.
rem Open positions are still closed by the exit AI, data recording goes on. Resume-Vivaly.bat undoes it.
cd /d "%~dp0"
echo paused> "data\vivaly\pause.flag"
echo Vivaly: obuchenie i novye sdelki na pauze. Snyat pauzu: Resume-Vivaly.bat
timeout /t 5 >nul
