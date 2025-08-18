@echo off
REM Quick activation script for the project virtual environment
if not exist venv (
    echo Virtual environment not found!
    echo Run setup-python.bat first to create the environment.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo Media Vectorizer Python 3.12 environment activated!
echo Python version: 
python --version
cmd /k