@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem owner 2.11.2026: separate Python for the raw neural network test (scripts\nn_q.py); the bot's .venv is not touched
echo Ставлю PyTorch для видеокарты в отдельную папку .venv-nn (около 3 ГБ, 5-15 минут)...
if not exist ".venv-nn\Scripts\python.exe" ".venv\Scripts\python.exe" -m venv .venv-nn
".venv-nn\Scripts\python.exe" -m pip install --upgrade pip
".venv-nn\Scripts\python.exe" -m pip install numpy
".venv-nn\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 ".venv-nn\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
".venv-nn\Scripts\python.exe" -c "import torch; print('PyTorch', torch.__version__, '- видеокарта:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'НЕ НАЙДЕНА')"
echo.
echo Готово. Теперь можно запускать NN-Train.bat
pause
