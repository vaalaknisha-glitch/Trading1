@echo off
cd /d "%~dp0"
if not exist "data\ada_bot\sequence_learning\continuous_v1" mkdir "data\ada_bot\sequence_learning\continuous_v1"
echo PAUSED>"data\ada_bot\sequence_learning\continuous_v1\PAUSE"
echo Weight updates paused. Forecast recording continues.
pause
