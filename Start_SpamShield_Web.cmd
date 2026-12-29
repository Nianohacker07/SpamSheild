@echo off
setlocal EnableExtensions
title SpamShield - Web GUI Launcher
cd /d "%~dp0"

echo ========================================================================
echo   SpamShield - NLP Spam Detection Web GUI
echo ========================================================================
echo.

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:5000/' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] SpamShield is already running at http://127.0.0.1:5000
    echo [INFO] Opening SpamShield in your default browser...
    start "" "http://127.0.0.1:5000/"
    exit /b 0
)

call :resolve_python
if errorlevel 1 goto :error

echo [INFO] Using Python: %PY_CMD%
echo [INFO] Checking required packages...
%PY_CMD% -c "import flask, nltk, sklearn, pandas, joblib, matplotlib, seaborn" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing missing dependencies from requirements.txt...
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

echo [INFO] Starting SpamShield server on http://127.0.0.1:5000 ...
echo [INFO] Browser will open automatically once the server is ready.
echo [INFO] Keep this window open while using SpamShield. Press Ctrl+C to stop.
echo.

start "" /b powershell -NoProfile -Command "$u='http://127.0.0.1:5000/'; for($i=0;$i -lt 90;$i++){ try { $r=Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){ Start-Process $u; break } } catch {}; Start-Sleep -Seconds 1 }"

%PY_CMD% "%~dp0app.py"
if errorlevel 1 goto :error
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
echo [ERROR] SpamShield encountered an error and could not start.
pause
exit /b 1
