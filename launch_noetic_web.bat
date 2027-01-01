@echo off
setlocal
cd /d "%~dp0"
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
powershell -NoProfile -Command ^
  "$dir = '%APP_DIR%'; " ^
  "$py = (Get-Command pythonw -ErrorAction SilentlyContinue).Source; " ^
  "if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue).Source }; " ^
  "if (-not $py) { $py = (Get-Command py -ErrorAction SilentlyContinue).Source }; " ^
  "if (-not $py) { Write-Error 'Python not found on PATH.'; exit 1 }; " ^
  "$ready = $false; " ^
  "try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8765); $c.Close(); $ready = $true } catch {}; " ^
  "if (-not $ready) { " ^
  "  Start-Process -FilePath $py -ArgumentList '-B','demo.py','--web','--port','8765' -WorkingDirectory $dir; " ^
  "  for ($i = 0; $i -lt 40; $i++) { " ^
  "    Start-Sleep -Milliseconds 500; " ^
  "    try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8765); $c.Close(); $ready = $true; break } catch {} " ^
  "  } " ^
  "}; " ^
  "if ($ready) { Start-Process 'http://127.0.0.1:8765' } else { Write-Error 'Noetic server did not start on port 8765.'; exit 1 }"
