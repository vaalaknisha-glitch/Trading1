@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Загрузка истории funding Bybit (10-40 минут; можно закрыть и запустить снова - докачает)...
".venv\Scripts\python.exe" "..\_research\fetch_bybit_funding.py"
pause
