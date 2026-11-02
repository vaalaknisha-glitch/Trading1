@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem owner 2.11.2026: raw neural network test «Q» (research only, the bot keeps trading). Report: data\nn_q\otchet.txt
if not exist ".venv-nn\Scripts\python.exe" (
  echo Сначала запустите Install-PyTorch.bat
  pause
  exit /b 1
)
echo Сырая нейросеть «Q»: карточки из истории бота, обучение на видеокарте, честная проверка по месяцам.
echo Займёт несколько часов. Окно можно свернуть, бот торгует как обычно. Журнал: data\nn_q\run.log
set PYTHONIOENCODING=utf-8
if not exist "data\nn_q" mkdir "data\nn_q"
".venv-nn\Scripts\python.exe" -u scripts\nn_q.py 2>&1 | ".venv-nn\Scripts\python.exe" -c "import sys;f=open(r'data\nn_q\run.log','a',encoding='utf8');[(sys.stdout.write(l),sys.stdout.flush(),f.write(l),f.flush()) for l in sys.stdin]"
pause
