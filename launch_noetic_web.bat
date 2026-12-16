@echo off
cd /d "C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind"
powershell -NoProfile -Command ^
  "$pyw = 'C:\Users\user\AppData\Local\Python\pythoncore-3.15-64\pythonw.exe'; " ^
  "if (-not (Test-Path $pyw)) { $pyw = 'pythonw.exe' }; " ^
  "$ready = $false; " ^
  "try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8765); $c.Close(); $ready = $true } catch {}; " ^
  "if (-not $ready) { " ^
  "  Start-Process -FilePath $pyw -ArgumentList '-B','demo.py','--web','--port','8765' -WorkingDirectory 'C:\Users\user\.gemini\antigravity\scratch\noetic-abstract-mind'; " ^
  "  for ($i = 0; $i -lt 30; $i++) { " ^
  "    Start-Sleep -Milliseconds 500; " ^
  "    try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8765); $c.Close(); $ready = $true; break } catch {} " ^
  "  } " ^
  "}"
start "" "http://127.0.0.1:8765"
