@echo off
cd /d "C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind"
start "" pythonw demo.py --app
if errorlevel 1 (
    start "" python demo.py --app
)
