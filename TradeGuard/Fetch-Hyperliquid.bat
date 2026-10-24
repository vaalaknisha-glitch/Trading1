@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo Скачиваю сделки кошельков Hyperliquid (для проверки Claude). Можно закрыть и запустить снова - продолжит.
".venv\Scripts\python.exe" ..\_research\hyperliquid_2026-10-24\fetch_hyperliquid.py
pause
