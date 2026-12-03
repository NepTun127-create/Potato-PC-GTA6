@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

echo.
echo ============================================================
echo   Potato PC Benchmark - One-Click Demo (Windows)
echo ============================================================
echo.

REM --- 1. Locate a working Python 3 interpreter -------------------------------
set "PYTHON="
python --version >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON=python"
) else (
    py -3 --version >nul 2>&1
    if %errorlevel%==0 set "PYTHON=py -3"
)

if "%PYTHON%"=="" (
    echo [ERROR] Python 3 was not found on this machine.
    echo.
    echo Please install Python 3.12+ from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked during install.
    echo.
    pause
    exit /b 1
)

echo [1/5] Python found: %PYTHON%
echo.

REM --- 2. Create and activate a virtual environment --------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [2/5] Creating virtual environment (.venv)...
    %PYTHON% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Virtual environment already exists.
)
call ".venv\Scripts\activate.bat"
echo.

REM --- 3. Install dependencies ----------------------------------------------
echo [3/5] Installing dependencies (this may take a minute)...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)
echo.

REM --- 4. Run the full automated test suite ---------------------------------
echo [4/5] Running the automated test suite...
python -m unittest discover -s tests -v
if errorlevel 1 (
    echo [WARNING] Some tests failed. See output above.
)
echo.

REM --- 5. Run the pipeline in safe preview mode -----------------------------
echo [5/5] Running the pipeline in preview mode (no TikTok upload)...
python -m src.main --dry-run
if errorlevel 1 (
    echo [ERROR] The pipeline failed. See output above.
    pause
    exit /b 1
)
echo.

REM --- 6. Open the newest rendered video ------------------------------------
set "NEWEST="
for /f "delims=" %%F in ('dir /b /o-d "output\*.mp4" 2^>nul') do (
    if not defined NEWEST set "NEWEST=output\%%F"
)

if defined NEWEST (
    echo Opening the rendered video: %NEWEST%
    start "" "%NEWEST%"
) else (
    echo [WARNING] No rendered .mp4 found in output\.
)
echo.

echo ============================================================
echo   Done! The demo completed successfully.
echo   Rendered video: %NEWEST%
echo ============================================================
echo.
pause
endlocal
