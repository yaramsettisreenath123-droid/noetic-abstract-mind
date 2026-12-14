@echo off
cd /d "C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind"
powershell -NoProfile -Command "if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 8765 -InformationLevel Quiet)) { Start-Process -FilePath 'pythonw.exe' -ArgumentList '-B','demo.py','--web','--port','8765' -WorkingDirectory 'C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind'; Start-Sleep -Seconds 2 }"
start "" "http://127.0.0.1:8765"
