@echo off
echo ========================================
echo  Chatterbox TTS Server Startup
echo ========================================
echo.

cd /d %~dp0
echo Working directory: %CD%
echo.

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Starting server...
python run.py

pause
