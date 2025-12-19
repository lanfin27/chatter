@echo off
setlocal EnableDelayedExpansion
title Chatterbox TTS - Setup Python 3.11 Virtual Environment

echo.
echo ============================================================
echo     Chatterbox TTS - Python 3.11 Virtual Environment
echo ============================================================
echo.

REM Delete existing venv if it exists
if exist "venv" (
    echo [INFO] Removing existing virtual environment...
    rmdir /s /q venv
    echo [OK] Old venv removed
    echo.
)

REM ============================================================
REM Find Python 3.11 using py launcher (RECOMMENDED)
REM ============================================================

echo [1/4] Searching for Python 3.11...
echo.

REM Method 1: Use py launcher (most reliable on Windows)
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 --version >nul 2>&1
    if not errorlevel 1 (
        echo [OK] Found Python 3.11 via py launcher
        echo.
        echo [2/4] Creating virtual environment with py -3.11...
        py -3.11 -m venv venv
        goto :check_venv
    )
)

REM Method 2: Direct path check
set "PYTHON311_PATH="

REM Check common installation paths
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "C:\Python311\python.exe"
    "C:\Program Files\Python311\python.exe"
    "C:\Program Files (x86)\Python311\python.exe"
) do (
    if exist %%P (
        set "PYTHON311_PATH=%%~P"
        echo [OK] Found Python 3.11 at: %%~P
        goto :found_python
    )
)

REM Python 3.11 not found
echo.
echo ============================================================
echo     [ERROR] Python 3.11 NOT FOUND!
echo ============================================================
echo.
echo Chatterbox TTS requires Python 3.11 (NOT 3.12 or 3.13)
echo.
echo Please install Python 3.11:
echo.
echo   1. Download from:
echo      https://www.python.org/downloads/release/python-3119/
echo.
echo   2. Choose: Windows installer (64-bit)
echo.
echo   3. IMPORTANT during installation:
echo      [ ] Add Python to PATH  (DO NOT CHECK!)
echo      [x] Install launcher for all users
echo.
echo   4. After installation, run this script again.
echo.
echo ============================================================
echo.
echo Opening download page...
start https://www.python.org/downloads/release/python-3119/
pause
exit /b 1

:found_python
echo.
echo [2/4] Creating virtual environment...
"%PYTHON311_PATH%" -m venv venv

:check_venv
REM Verify venv was created
if not exist "venv\Scripts\activate.bat" (
    echo.
    echo [ERROR] Failed to create virtual environment!
    echo.
    echo Possible solutions:
    echo   1. Run as Administrator
    echo   2. Check disk space
    echo   3. Reinstall Python 3.11
    echo.
    pause
    exit /b 1
)

echo [OK] Virtual environment created successfully
echo.

REM Activate and verify Python version
echo [3/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo [4/4] Verifying Python version in venv...
python --version
python -c "import sys; print('Python path:', sys.executable)"
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip -q

echo.
echo ============================================================
echo     SUCCESS! Virtual Environment Ready
echo ============================================================
echo.
echo Location: %CD%\venv
echo.
echo NEXT STEP: Run install.bat
echo.
pause
endlocal
