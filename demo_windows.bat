@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ENABLE_OFFLINE_FALLBACK=true"

echo.
echo ============================================================
echo   Potato PC Benchmark - One-Click Demo (Windows)
echo ============================================================
echo.

REM --- 1. Locate a working Python 3 interpreter -------------------------------
set "SYS_PYTHON="

py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PYTHON=py -3"
) else (
    python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if not errorlevel 1 set "SYS_PYTHON=python"
)

if "%SYS_PYTHON%"=="" (
    echo [ERROR] Python 3.10+ was not found on this machine.
    echo.
    echo Please install Python 3.12 from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked during install.
    echo.
    pause
    exit /b 1
)

echo [1/7] Python found: %SYS_PYTHON%
echo.

REM --- 2. Create the virtual environment (idempotent) ------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [2/7] Creating virtual environment (.venv)...
    %SYS_PYTHON% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/7] Virtual environment already exists.
)
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
echo.

REM --- 3. Install dependencies only when missing (offline-safe) --------------
"%VENV_PY%" -c "import dotenv, requests, imageio_ffmpeg" >nul 2>&1
if errorlevel 1 (
    echo [3/7] Installing dependencies from requirements.txt...
    "%VENV_PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
    if errorlevel 1 (
        echo [WARNING] Dependency install failed. If you are offline and the
        echo           packages are already cached, continuing anyway...
    )
) else (
    echo [3/7] Dependencies already installed.
)
echo.

REM --- 4. Run the full automated test suite ----------------------------------
echo [4/7] Running the automated test suite...
"%VENV_PY%" -m unittest discover -s tests -v
if errorlevel 1 (
    echo.
    echo [ERROR] Unit tests failed. See output above.
    pause
    exit /b 1
)
echo.

REM --- 5. Run the pipeline in safe preview mode ------------------------------
echo [5/7] Running the pipeline in preview mode (no TikTok upload)...
"%VENV_PY%" -m src.main --dry-run
if errorlevel 1 (
    echo [ERROR] The pipeline failed. See output above.
    pause
    exit /b 1
)
echo.

REM --- 6. Rebuild the Mission Control dashboard ------------------------------
echo [6/7] Rebuilding the Mission Control dashboard (docs\index.html)...
"%VENV_PY%" -m src.dashboard
if errorlevel 1 (
    echo [WARNING] Dashboard generation failed; continuing anyway...
)
echo   Dashboard: %CD%\docs\index.html
echo.

REM --- 7. Open the newest rendered video -------------------------------------
set "LATEST_MP4="
for /f "delims=" %%F in ('dir /b /a-d /o-d "output\*.mp4" 2^>nul') do (
    if not defined LATEST_MP4 set "LATEST_MP4=%%F"
)

if defined LATEST_MP4 (
    echo [7/7] Opening the rendered video: output\%LATEST_MP4%
    start "" "%CD%\output\%LATEST_MP4%"
) else (
    echo [7/7] No rendered .mp4 found in output\.
)
echo.

echo ============================================================
echo   Done! The demo completed successfully.
if defined LATEST_MP4 (
    echo   Rendered video: output\%LATEST_MP4%
)
echo ============================================================
echo.
pause
endlocal
