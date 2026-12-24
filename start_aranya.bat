@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
  echo ARANYA could not find its local Python environment at .venv\Scripts\python.exe
  echo.
  echo First-time setup:
  echo   python -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

if not exist "%~dp0frontend\dist\index.html" (
  echo The web interface has not been built yet. Building frontend now...
  pushd "%~dp0frontend"
  call npm ci
  call npm run build
  popd
)

echo.
echo ============================================================
echo   ARANYA - Wildlife Discovery ^& Conservation Intelligence
echo   Checking port 8000 for stale server processes...
echo ============================================================
powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8000); $c.Close(); exit 1 } catch { exit 0 }"
if errorlevel 1 (
  echo.
  echo WARNING: Port 8000 is already in use by an existing process!
  echo Please close any old ARANYA terminal window first, then run start_aranya.bat again.
  echo.
  powershell -NoProfile -Command "netstat -ano | Select-String ':8000.*LISTENING'"
  pause
  exit /b 1
)

echo   Checking model weights (auto-downloads BirdNET / MegaDetector if online)...
"%VENV_PY%" "%~dp0scripts\bootstrap_evaluator.py"

echo.
echo   Starting local server at http://127.0.0.1:8000/
echo   Using verified project environment: .venv
echo   Close this window or press Ctrl+C to stop.
echo ============================================================
echo.

start "" "http://127.0.0.1:8000/"
"%VENV_PY%" "%~dp0scripts\run_evidence_lab.py" --port 8000
pause
