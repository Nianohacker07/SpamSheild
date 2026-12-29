@echo off
setlocal EnableExtensions
title SpamShield - CLI and Interactive Mode
cd /d "%~dp0"

echo ========================================================================
echo   SpamShield - NLP Pipeline ^& Interactive CLI
echo ========================================================================
echo.

call :resolve_python
if errorlevel 1 goto :error

echo [INFO] Using Python: %PY_CMD%
%PY_CMD% "%~dp0main.py" --interactive
if errorlevel 1 goto :error

echo.
pause
goto :eof

:resolve_python
where python >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    exit /b 0
)
where py >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3"
    exit /b 0
)
if exist "C:\Users\Zulqarnain Ahmed\AppData\Local\Programs\Python\Python314\python.exe" (
    set "PY_CMD="C:\Users\Zulqarnain Ahmed\AppData\Local\Programs\Python\Python314\python.exe""
    exit /b 0
)
echo [ERROR] Python was not found on PATH. Please install Python 3.10+ and try again.
exit /b 1

:error
echo.
echo [ERROR] SpamShield CLI exited with an error.
pause
exit /b 1
