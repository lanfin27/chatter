@echo off
setlocal
title Chatterbox TTS - Install Dependencies

echo.
echo ============================================================
echo     Chatterbox TTS - Install Dependencies
echo ============================================================
echo.

REM ============================================================
REM Check virtual environment
REM ============================================================

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found!
    echo.
    echo Please run setup_venv.bat first.
    echo.
    pause
    exit /b 1
)

echo [OK] Virtual environment found
call venv\Scripts\activate.bat
echo [OK] Activated
echo.

REM ============================================================
REM Verify Python version
REM ============================================================

echo [1/6] Checking Python version...
python --version

REM Check if Python is 3.11 or 3.10
python -c "import sys; v=sys.version_info; exit(0 if v.major==3 and 10<=v.minor<=11 else 1)"
if errorlevel 1 (
    echo.
    echo ============================================================
    echo     [ERROR] Wrong Python Version!
    echo ============================================================
    echo.
    echo Current venv has Python 3.12 or 3.13 which is NOT compatible.
    echo Chatterbox TTS requires Python 3.10 or 3.11.
    echo.
    echo Please run these commands:
    echo   1. rmdir /s /q venv
    echo   2. setup_venv.bat  (make sure Python 3.11 is installed)
    echo.
    pause
    exit /b 1
)

echo [OK] Python version is compatible
echo.

REM ============================================================
REM Check GPU
REM ============================================================

echo [2/6] Checking GPU...
set "CUDA_MODE=0"
nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>&1
if not errorlevel 1 (
    nvidia-smi --query-gpu=name --format=csv,noheader
    set "CUDA_MODE=1"
    echo [OK] NVIDIA GPU detected - will use CUDA
) else (
    echo [INFO] No NVIDIA GPU - will use CPU mode
)
echo.

REM ============================================================
REM Upgrade pip
REM ============================================================

echo [3/6] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel -q
echo [OK] pip upgraded
echo.

REM ============================================================
REM Install NumPy (PRE-BUILT WHEEL - NO COMPILATION)
REM ============================================================

echo [4/6] Installing NumPy (pre-built wheel)...

REM For Python 3.11, pre-built wheels exist for numpy 1.26.x
pip install numpy==1.26.4 --only-binary=numpy
if errorlevel 1 (
    echo [WARNING] numpy 1.26.4 wheel not found, trying 1.25.2...
    pip install numpy==1.25.2 --only-binary=numpy
    if errorlevel 1 (
        echo [WARNING] Trying any numpy less than 2.0...
        pip install "numpy>=1.24.0,<2.0.0" --only-binary=numpy
    )
)

REM Verify numpy installed
python -c "import numpy; print('[OK] NumPy', numpy.__version__)" 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] NumPy installation failed!
    echo This usually means the virtual environment has wrong Python version.
    echo.
    echo Please delete venv and run setup_venv.bat again.
    pause
    exit /b 1
)
echo.

REM ============================================================
REM Install PyTorch
REM ============================================================

echo [5/6] Installing PyTorch (this takes 5-15 minutes)...

if "%CUDA_MODE%"=="1" (
    echo Installing CUDA version for GPU...

    REM Try nightly first (RTX 5070 support)
    pip install --pre torch torchaudio --index-url https://download.pytorch.org/whl/nightly/cu126
    if errorlevel 1 (
        echo [WARNING] Nightly failed, trying stable cu124...
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        if errorlevel 1 (
            echo [WARNING] cu124 failed, trying cu121...
            pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
        )
    )
) else (
    echo Installing CPU version...
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
)

REM Verify PyTorch
python -c "import torch; print('[OK] PyTorch', torch.__version__)"
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed!
    pause
    exit /b 1
)
echo.

REM ============================================================
REM Install Chatterbox TTS
REM ============================================================

echo [6/6] Installing Chatterbox TTS and dependencies...

REM Install dependencies first
pip install einops encodec huggingface_hub tokenizers transformers -q
pip install tqdm omegaconf s3tokenizer soundfile -q
pip install scipy -q

REM Install chatterbox without dependencies (we installed them manually)
pip install chatterbox-tts --no-deps -q

REM Install server dependencies
pip install fastapi uvicorn python-multipart -q
pip install pydantic pydantic-settings -q
pip install pydub aiofiles requests -q

echo.
echo ============================================================
echo     Verifying Installation
echo ============================================================
echo.

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import fastapi; print('FastAPI:', fastapi.__version__)"
python -c "import chatterbox; print('Chatterbox: OK')" 2>nul || echo Chatterbox: Check needed

echo.
echo ============================================================
echo     Installation Complete!
echo ============================================================
echo.
echo To start the server: run.bat
echo.
pause
endlocal
