@echo off
setlocal
title Chatterbox TTS Server

echo.
echo ============================================================
echo     Chatterbox TTS API Server
echo ============================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found!
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

python run.py

pause
endlocal
