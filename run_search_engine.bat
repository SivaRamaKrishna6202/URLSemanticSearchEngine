@echo off
setlocal
cd /d "%~dp0"
echo Checking Python launcher...
py --version
if errorlevel 1 (
    echo Python was not found. Install Python 3.9 or newer, then try again.
    pause
    exit /b 1
)
echo.
echo Installing project dependencies. This may take several minutes...
py -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)
echo.
echo Starting URL-based semantic search...
py search_engine.py
pause
