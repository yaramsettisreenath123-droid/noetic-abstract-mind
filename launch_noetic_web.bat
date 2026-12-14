@echo off
cd /d "C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind"
netstat -ano | findstr ":8765 " | findstr "LISTENING" >nul
if errorlevel 1 (
    start "Noetic Mind Server" /min cmd /c "python demo.py --web --port 8765"
    timeout /t 2 /nobreak >nul
)
start "" "http://127.0.0.1:8765"
