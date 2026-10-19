@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Загрузка истории 100 монет для проверки "Капитуляции" (свечи + стакан, с октября 2025).
echo Это может занять 1-2 часа. Окно можно свернуть, но не закрывать. Повторный запуск продолжит с места остановки.
".venv\Scripts\python.exe" C:\Trading\_research\download_binance_flow.py --symbols-file C:\Trading\_research\capit_coins2.txt --start 2025-10-01 --kinds klines_1m,bookDepth --workers 12
echo.
echo Готово! Напиши Claude.
pause
