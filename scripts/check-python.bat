@echo off
REM Quick check script to verify Python 3.12 setup
echo Checking Python 3.12 setup for Media Vectorizer...
echo.

REM Check if Python 3.12 is installed
echo Checking Python 3.12 availability...
py -3.12 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python 3.12 is NOT installed
    echo Please install from: https://www.python.org/downloads/windows/
) else (
    echo ✅ Python 3.12 is available
    py -3.12 --version
)

echo.

REM Check if virtual environment exists
if exist venv (
    echo ✅ Virtual environment exists
    
    REM Activate and check versions
    call venv\Scripts\activate.bat >nul 2>&1
    echo Current Python version:
    python --version
    
    echo.
    echo Checking AI libraries...
    python -c "import sys; sys.path.insert(0, '.'); import torch; print('✅ PyTorch:', torch.__version__)" 2>nul || echo "❌ PyTorch not installed"
    python -c "import sys; sys.path.insert(0, '.'); import transformers; print('✅ Transformers:', transformers.__version__)" 2>nul || echo "❌ Transformers not installed"
    python -c "import sys; sys.path.insert(0, '.'); import sentence_transformers; print('✅ Sentence-Transformers:', sentence_transformers.__version__)" 2>nul || echo "❌ Sentence-Transformers not installed"
) else (
    echo ❌ Virtual environment does not exist
    echo Run setup-python.bat to create it
)

echo.
pause