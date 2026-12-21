@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || goto failed
if not exist "runtime\python.exe" (
  echo Missing runtime\python.exe. Extract the complete Windows release first.
  echo https://github.com/xijieminxin/ArkCCIP/releases/latest
  goto failed
)
if not exist "launch_web.py" goto failed
if /i "%~1"=="--check" goto check
echo Starting ArkCCIP...
"runtime\python.exe" -s -B -X utf8 launch_web.py
if errorlevel 1 goto failed
echo Copy the URL into your browser. Press any key to close this window only.
pause >nul
popd
exit /b 0
:check
"runtime\python.exe" -s -B -X utf8 -c "import app,launch_web,numpy,onnxruntime; print('ArkCCIP imports OK')"
set "rc=%errorlevel%"
popd
exit /b %rc%
:failed
echo If a URL appeared above, copy it to your browser. See state\startup.log.
pause
exit /b 1
