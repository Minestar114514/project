@echo off
setlocal
set "PORT=8011"

echo Stopping service on port %PORT% ...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /C:":%PORT% " ^| findstr /C:"LISTENING"') do (
    echo   killing PID %%a
    taskkill /PID %%a /T /F >nul 2>&1
)
echo Done.
timeout /t 2 >nul
exit /b 0
