@echo off
cd /d "%~dp0"
if not exist "data\ada_bot\forward_paper\7feca359a70e" mkdir "data\ada_bot\forward_paper\7feca359a70e"
echo PAUSED>"data\ada_bot\forward_paper\7feca359a70e\PAUSE"
echo New PAPER entries paused. Existing PAPER position remains managed.
pause
