@echo off
setlocal
cd /d "%~dp0" || goto failed
if /i "%~1"=="--check" goto check
echo Starting ArkCCIP...
"runtime\python.exe" -s -B -X utf8 launch_web.py
if errorlevel 1 goto failed
echo Copy the URL into your browser. Press any key to close this window only.
pause >nul
exit /b 0
:check
"runtime\python.exe" -s -B -X utf8 -c "import app,launch_web,numpy,onnxruntime; print('ArkCCIP imports OK')"
exit /b %errorlevel%
:failed
echo If a URL appeared above, copy it to your browser. See state\startup.log.
pause
exit /b 1
