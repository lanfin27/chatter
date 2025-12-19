@echo off
setlocal
title Chatterbox TTS - Model Preloader

echo.
echo ============================================================
echo     Chatterbox TTS - Model Preloader
echo ============================================================
echo.

cd /d C:\Users\KIMJAEHEON\chatter

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] venv not found!
    echo Please run setup_venv.bat and install.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
python preload_model.py
pause
endlocal
