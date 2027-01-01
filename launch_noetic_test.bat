@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
where python >nul 2>&1 || set "PY=py -3"

:menu
cls
echo ======================================================
echo   NOETIC ABSTRACT MIND - TEST & LAUNCH SHORTCUT
echo ======================================================
echo   1. Run verified reasoning tests (61 tests)
echo   2. Run 100-probe generalization benchmark
echo   3. Launch Web Dashboard (browser)
echo   4. Launch Interactive REPL chat
echo   5. Run quick live reasoning probe
echo   6. Create Windows Desktop Shortcuts
echo   0. Exit
echo ======================================================
set /p choice="Choose an option [1-6, 0]: "

if "%choice%"=="1" (
    %PY% -m unittest tests/test_problem_reverse_engineer.py tests/test_cognitive.py tests/test_scenarios.py tests/test_regressions.py -v
    pause
    goto menu
)
if "%choice%"=="2" (
    %PY% benchmarks/generalization.py
    pause
    goto menu
)
if "%choice%"=="3" (
    call "%~dp0launch_noetic_web.bat"
    goto menu
)
if "%choice%"=="4" (
    %PY% -B demo.py --interactive
    pause
    goto menu
)
if "%choice%"=="5" (
    %PY% -c "from noetic import NoeticMind; m = NoeticMind(auto_seed=False, db_path=None, auto_persist=False, test_mode=True); [print('\nQ:', q, '\nA:', m.converse(q)) for q in ['A pump fills a tank in 6 hours and another fills it in 3 hours. Working together, how long does it take?', 'Meeting A starts at 2:15 PM and lasts 95 minutes. When does it end?', 'Box A weighs 12 kg. Box B weighs twice as much as Box A. Box C weighs 5 kg less than Box B. Which box is heaviest and how much does it weigh?', 'A store sells shirts for $20 each. It offers a 25%% discount on 4 shirts, then adds 10%% tax. What is the total cost?', 'Maya had 48 stickers. She gave 1/4 to Leo, then bought 7 more. How many does she have?']]"
    pause
    goto menu
)
if "%choice%"=="6" (
    call "%~dp0create_desktop_shortcut.bat"
    pause
    goto menu
)
if "%choice%"=="0" exit /b 0
goto menu
