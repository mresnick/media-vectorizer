@echo off
REM Setup Python 3.12 environment for Media Vectorizer
echo Setting up Python 3.12 environment for Media Vectorizer...

REM Check if Python 3.12 is available
py -3.12 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python 3.12 is not installed!
    echo Please install Python 3.12 from: https://www.python.org/downloads/windows/
    echo Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo Python 3.12 found!

REM Remove existing virtual environment if it exists
if exist venv (
    echo Removing existing virtual environment...
    rmdir /s /q venv
)

REM Create new virtual environment with Python 3.12
echo Creating virtual environment with Python 3.12...
py -3.12 -m venv venv

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo Installing project dependencies...
pip install -r requirements-dev.txt

REM Verify installation
echo.
echo Verifying installation...
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import sentence_transformers; print(f'Sentence-Transformers: {sentence_transformers.__version__}')"

echo.
echo Setup complete! Virtual environment is ready.
echo To activate in future sessions, run: venv\Scripts\activate.bat
echo To run tests: python -m pytest tests/unit/test_models/ -v
pause