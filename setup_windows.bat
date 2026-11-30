@echo off
REM Backend setup for Windows: creates .\venv and installs requirements.txt.
setlocal
cd /d "%~dp0"

set "PY_BIN=%PYTHON%"
if "%PY_BIN%"=="" set "PY_BIN=py -3"
%PY_BIN% -c "import sys; assert sys.version_info >= (3,10), 'Python 3.10+ required'" 2>nul
if errorlevel 1 (
  set "PY_BIN=python"
)
%PY_BIN% -c "import sys; assert sys.version_info >= (3,10), 'Python 3.10+ required'"
if errorlevel 1 (
  echo ERROR: Python 3.10+ not found. Install Python or set PYTHON=...
  exit /b 1
)

echo ==^> Creating virtual environment...
%PY_BIN% -m venv venv
if errorlevel 1 exit /b 1

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install --upgrade -r requirements.txt
if errorlevel 1 exit /b 1

if not exist .env (
  copy .env.example .env >nul
  echo ==^> Created .env from .env.example
)

if not exist weights mkdir weights
echo ==^> Backend setup complete. Next: run_windows.bat
endlocal
