@echo off
cd /d "%~dp0"
echo ==============================================================
echo   Sign Language ML - Real-Time Sign Detection
echo ==============================================================
echo Starting application...
call "%~dp0.venv\Scripts\python.exe" detect_sign.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application exited with error code %ERRORLEVEL%.
)
pause
