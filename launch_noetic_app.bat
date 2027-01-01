@echo off
setlocal
cd /d "%~dp0"
where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw -B demo.py --app
    exit /b 0
)
where py >nul 2>&1
if %errorlevel%==0 (
    start "" py -3 -B demo.py --app
    exit /b 0
)
start "" python -B demo.py --app
