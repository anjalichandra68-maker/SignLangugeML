@echo off
cd /d "%~dp0"
echo ==============================================================
echo   Sign Language ML - Sentence Builder Interface
echo ==============================================================
echo Starting application...
call "%~dp0.venv\Scripts\python.exe" sentence.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application exited with error code %ERRORLEVEL%.
)
pause
