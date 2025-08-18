@echo off
REM Windows batch script to run integration tests for Media Vectorizer

echo Media Vectorizer Integration Test Runner
echo =========================================

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    exit /b 1
)

REM Change to project directory
cd /d "%~dp0\.."

REM Run the Python test runner
python scripts\run-integration-tests.py %*

REM Pause to see results if run directly
if "%1"=="" pause