@echo off
setlocal
cd /d "%~dp0"
title VeriStock - Decision-Aware Restaurant Supply Chain

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.11+ not found on PATH.
  pause
  exit /b 1
)

python -c "import streamlit, pandas, numpy, scipy, sklearn, plotly, torch" >nul 2>nul
if errorlevel 1 (
  echo Installing required dependencies...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo ERROR: Dependency installation failed.
    pause
    exit /b 1
  )
)

echo Starting VeriStock Dashboard on http://localhost:8501 ...
start "" powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://localhost:8501'"
python -m streamlit run app.py --server.address localhost --server.port 8501 --browser.gatherUsageStats false
endlocal
