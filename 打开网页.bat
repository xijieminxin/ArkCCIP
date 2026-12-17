@echo off
setlocal
cd /d "%~dp0" || goto failed
if /i "%~1"=="--check" goto check
echo Opening ArkCCIP...
"runtime\python.exe" -s -B -X utf8 launch_web.py
if errorlevel 1 goto failed
exit /b 0
:check
"runtime\python.exe" -s -B -X utf8 -c "import app,launch_web,numpy,onnxruntime; print('ArkCCIP imports OK')"
exit /b %errorlevel%
:failed
echo ArkCCIP failed. Check state\startup.log and the runtime folder.
pause
exit /b 1
