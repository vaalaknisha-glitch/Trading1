@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Месячная история: вся цепочка бота на закреплённом месяце 29.09-29.10, без подглядывания в будущее.
rem Живую торговлю не трогает. Результат: data\replay\папка_прогона\otchet.md
".venv\Scripts\python.exe" scripts\month_replay.py --month main --label "как бот сейчас" %*
pause
