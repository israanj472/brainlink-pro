@echo off
setlocal
title BrainLink Pro - Dashboard EEG
cd /d "%~dp0"

echo ============================================================
echo   BrainLink Pro - Tableau de bord EEG
echo   http://127.0.0.1:5000
echo ============================================================
echo.

rem --- Si le serveur repond deja, on ouvre seulement le navigateur ---
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:5000/' -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
    echo Le serveur est deja actif : ouverture du navigateur.
    start "" http://127.0.0.1:5000
    timeout /t 2 >nul
    exit /b 0
)

echo Demarrage du serveur Python...
start "BrainLink Pro - Navigateur" /min cmd /c "timeout /t 3 >nul && start "" http://127.0.0.1:5000"
python -m webapp.app

echo.
echo Le serveur s'est arrete.
echo Verifiez que Flask et bleak sont installes :
echo   python -m pip install -r requirements.txt
pause
