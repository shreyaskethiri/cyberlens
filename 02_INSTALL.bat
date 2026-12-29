@echo off
setlocal
pushd "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup\install_cyberlens.ps1" %*
set "EC=%ERRORLEVEL%"
popd
if "%~1"=="--nopause" exit /b %EC%
echo.
pause
exit /b %EC%
