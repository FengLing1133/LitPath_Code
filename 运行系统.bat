@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

if not exist "data\kg.json" (
    echo [LitPath] Data files not found in data\.
    echo First run:
    echo   python data\build_dataset.py
    echo   python data\augment_evidence.py
    echo   python data\build_paraphrase.py
    echo Or copy the generated data JSON files into data\.
    pause
    exit /b 1
)

set "PY=E:\Develop\Anaconda3\envs\py310\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   LitPath - Scholarly Multi-hop QA
echo   http://127.0.0.1:5001
echo   Close this window to stop the server.
echo ============================================================
"%PY%" -X utf8 backend\app.py
pause