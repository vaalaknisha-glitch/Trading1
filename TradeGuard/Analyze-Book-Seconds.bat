@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Анализ посекундного стакана Bybit (data\flow_keep, 17-30.10) вокруг сигналов «Контр-пробой»...
echo Результат: _research\book_seconds_2026-11-01\otchet.md
".venv\Scripts\python.exe" "..\_research\book_seconds_2026-11-01\book_seconds.py"
echo.
echo Готово. Код выхода: %errorlevel%
pause
