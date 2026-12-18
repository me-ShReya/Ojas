@echo off
title Ojas - Machine Failure ^& Anomaly Prediction System
setlocal
cd /d "%~dp0"

REM Use project venv Python if available
if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=python"
)

echo Starting Ojas...
echo Machine Failure ^& Anomaly Prediction System
echo.
%PY% desktop_app.py
if errorlevel 1 (
  echo.
  echo App failed to start. Make sure dependencies are installed:
  echo   %PY% -m pip install -r requirements.txt
  echo.
  pause
)
