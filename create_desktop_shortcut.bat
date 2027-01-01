@echo off
setlocal
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
powershell -NoProfile -Command ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$desk = [Environment]::GetFolderPath('Desktop'); " ^
  "$s1 = $ws.CreateShortcut((Join-Path $desk 'Noetic Mind (Web).lnk')); " ^
  "$s1.TargetPath = (Join-Path '%APP_DIR%' 'launch_noetic_web.bat'); " ^
  "$s1.WorkingDirectory = '%APP_DIR%'; " ^
  "$s1.Description = 'Launch Noetic Abstract Mind Web Dashboard'; " ^
  "$s1.Save(); " ^
  "$s2 = $ws.CreateShortcut((Join-Path $desk 'Noetic Mind (Test).lnk')); " ^
  "$s2.TargetPath = (Join-Path '%APP_DIR%' 'launch_noetic_test.bat'); " ^
  "$s2.WorkingDirectory = '%APP_DIR%'; " ^
  "$s2.Description = 'Test and launch Noetic Abstract Mind'; " ^
  "$s2.Save(); " ^
  "Write-Host 'Created Desktop shortcuts: Noetic Mind (Web) and Noetic Mind (Test)'"
