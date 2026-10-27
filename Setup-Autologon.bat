@echo off
chcp 65001 >nul
title Vivaly BOT: автовход в Windows
rem Owner's request 27.10.2026: after a reboot (Windows update, power cut) the PC must sign in by itself, so the
rem restart helper, watchdog, scanner, training and data recorder come up without the owner at home.
rem 1) PC never sleeps while plugged in (the bot must run 24/7); the screen may still turn off.
rem 2) Microsoft Sysinternals Autologon (official Microsoft tool): the owner types the Windows password into ITS window;
rem    it is stored encrypted by Windows (LSA secret), never in a file and never seen by Claude.
rem Undo: run this file again and press "Disable" in the Autologon window.
cd /d "%~dp0"
echo 1) Отключаю сон компьютера при работе от сети (экран может гаснуть, бот - нет)...
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
echo.
set "AL=%~dp0TradeGuard\tools\Autologon64.exe"
if not exist "%~dp0TradeGuard\tools" mkdir "%~dp0TradeGuard\tools"
if not exist "%AL%" (
  echo 2) Скачиваю Autologon с сайта Microsoft Sysinternals...
  powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing 'https://live.sysinternals.com/Autologon64.exe' -OutFile $env:AL"
)
if not exist "%AL%" (
  echo Не скачалось. Скачайте Autologon вручную: https://learn.microsoft.com/sysinternals/downloads/autologon
  pause
  exit /b 1
)
echo.
echo Сейчас откроется окно Autologon:
echo   Username и Domain уже заполнены - проверьте,
echo   в поле Password введите пароль от Windows (или от учётной записи Microsoft),
echo   нажмите Enable. Пароль хранится зашифрованным в самой Windows.
echo.
start "" /wait "%AL%" -accepteula
echo.
echo Готово. После перезагрузки Windows войдёт сама, через 2-3 минуты сторож поднимет бота.
echo Проверить: перезагрузите ПК и через 5 минут откройте "Vivaly BOT" на рабочем столе.
pause
