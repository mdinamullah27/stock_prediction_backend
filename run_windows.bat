@echo off
REM Run the FastAPI backend (Windows).
setlocal
cd /d "%~dp0"

if not exist venv (
  echo ERROR: venv not found. Run setup_windows.bat first.
  exit /b 1
)
call venv\Scripts\activate.bat

REM HOST / PORT / LOG_LEVEL come from the environment if set, otherwise from .env.
REM All other settings (weights, GROQ_API_KEY, ...) are read from .env by the app
REM itself, so values set here are never overridden by the file.
if exist .env (
  for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if "%%A"=="HOST" set "ENV_HOST=%%B"
    if "%%A"=="PORT" set "ENV_PORT=%%B"
    if "%%A"=="LOG_LEVEL" set "ENV_LOG_LEVEL=%%B"
  )
)
if "%HOST%"=="" if not "%ENV_HOST%"=="" set "HOST=%ENV_HOST%"
if "%PORT%"=="" if not "%ENV_PORT%"=="" set "PORT=%ENV_PORT%"
if "%LOG_LEVEL%"=="" if not "%ENV_LOG_LEVEL%"=="" set "LOG_LEVEL=%ENV_LOG_LEVEL%"
if "%HOST%"=="" set "HOST=0.0.0.0"
if "%PORT%"=="" set "PORT=8000"
if "%LOG_LEVEL%"=="" set "LOG_LEVEL=info"

echo ==^> Starting backend on http://%HOST%:%PORT% (docs at /docs)
uvicorn app.main:app --host %HOST% --port %PORT% --log-level %LOG_LEVEL%
endlocal
