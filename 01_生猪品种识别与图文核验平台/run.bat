@echo off
REM ============================================================
REM  Pig Breed Verification Platform (port 8010)
REM  Weights live in ..\_weights  (no USB drive, no network)
REM ============================================================
setlocal
cd /d "%~dp0"

set "PORT=8010"
set "VENV=%~dp0.venv\Scripts\python.exe"

REM --- locate a python interpreter -----------------------------
set "PY="
if exist "%VENV%" set "PY=%VENV%"
if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 set "PY=py"
)
if not defined PY (
  where python >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo [ERROR] Python not found. Install Python 3.10+ and add it to PATH.
  echo         Or create a virtualenv:  python -m venv .venv
  pause
  exit /b 1
)

REM --- offline: never reach out to huggingface.co --------------
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "HF_HOME=%CD%\..\.hf-cache"
set "TRANSFORMERS_CACHE=%CD%\..\.hf-cache"
set "PYTHONIOENCODING=utf-8"

echo ============================================================
echo   Pig Breed Verification Platform
echo   http://127.0.0.1:%PORT%
echo ============================================================
echo.

REM --- dependency check (install once) -------------------------
%PY% -c "import fastapi, uvicorn, jinja2, torch, transformers, cv2, ultralytics" >nul 2>&1
if errorlevel 1 (
  echo [1/2] Installing dependencies from requirements.txt ...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] pip install failed. Check your network and pip index.
    pause
    exit /b 1
  )
)

REM --- weights: download if missing ----------------------------
if not exist "..\_weights\bert-base-chinese\model.safetensors" (
  echo [WARN] weights missing: ..\_weights\bert-base-chinese
  echo        trying to download them now ...
  %PY% ..\_tools\download_weights.py bert
  if errorlevel 1 (
    echo [WARN] download failed, the app will run with the hash fallback encoder
  )
)
if not exist "..\_weights\yolo\yolov8n.pt" (
  echo [WARN] weights missing: ..\_weights\yolo\yolov8n.pt
  %PY% ..\_tools\download_weights.py yolo
)

REM --- 1) already listening -> just open the browser ------------
netstat -ano | findstr /C:":%PORT% " | findstr /C:"LISTENING" >nul
if not errorlevel 1 (
  echo [INFO] Port %PORT% already in use, opening browser only.
  start "" "http://127.0.0.1:%PORT%"
  exit /b 0
)

REM --- 2) first run: build the sample index ---------------------
if not exist "data\index\samples_vectors.npy" (
  echo [1/2] Building sample index ...
  %PY% scripts\build_index.py
  if errorlevel 1 (
    echo [ERROR] Index build failed.
    pause
    exit /b 1
  )
  echo.
)

REM --- 3) start the server in its own window -------------------
echo [2/2] Starting server window ...
start "PIG-VERIFY :%PORT%" cmd /k ""%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%"

REM --- 4) wait for the port (up to 300s), then open browser -----
set /a TRIES=0
:wait
set /a TRIES+=1
timeout /t 1 /nobreak >nul
netstat -ano | findstr /C:":%PORT% " | findstr /C:"LISTENING" >nul
if not errorlevel 1 goto ready
if %TRIES% GEQ 300 goto failed
goto wait

:ready
echo.
echo Server ready.
echo   App  : http://127.0.0.1:%PORT%
echo   Stop : close the server window, or run stop.bat
echo.
start "" "http://127.0.0.1:%PORT%"
timeout /t 3 /nobreak >nul
exit /b 0

:failed
echo.
echo [ERROR] Server not ready in 300s. Check the server window for details.
pause
exit /b 1
