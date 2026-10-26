@echo off
chcp 65001 >nul
title Vivaly BOT: связь папки с GitHub
rem One time (owner's decision 26.10.2026): makes C:\Trading a git copy of github.com/vaalaknisha-glitch/Trading.
rem It changes NO files and stops nothing: it only records which version of the code this PC has, so updates can be
rem checked exactly. Data, keys, .venv and backups stay outside git (.gitignore). Safe to run again.
cd /d "%~dp0"
set "GIT=git"
where git >nul 2>&1
if not errorlevel 1 goto have_git
if exist "C:\Program Files\Git\cmd\git.exe" goto set_path
echo Устанавливаю Git для Windows (нужно один раз, может спросить разрешение)...
winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
if not exist "C:\Program Files\Git\cmd\git.exe" (
  echo Git не установился. Скачайте его с https://git-scm.com/download/win и запустите этот файл ещё раз.
  pause
  exit /b 1
)
:set_path
set "GIT=C:\Program Files\Git\cmd\git.exe"
:have_git
if exist ".git" goto sync
"%GIT%" init -q -b main
"%GIT%" config core.autocrlf false
"%GIT%" remote add origin https://github.com/vaalaknisha-glitch/Trading.git
:sync
echo Связываюсь с GitHub (в первый раз откроется окно входа в GitHub - войдите своим аккаунтом)...
"%GIT%" fetch -q origin main
if errorlevel 1 (
  echo Не удалось получить код с GitHub. Проверьте интернет и вход в GitHub, затем запустите файл ещё раз.
  pause
  exit /b 1
)
rem --mixed: only git's own index moves to the GitHub version; files on disk are not touched.
"%GIT%" reset -q --mixed origin/main
"%GIT%" branch -q --set-upstream-to=origin/main main
echo.
echo Готово. Папка связана с GitHub. Ниже файлы, которые на ПК отличаются от GitHub (пусто = всё совпадает):
"%GIT%" status --short --untracked-files=no
echo.
pause
