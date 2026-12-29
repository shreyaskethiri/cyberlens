@echo off
setlocal
pushd "%~dp0"
set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
"%PYEXE%" "%~dp0scripts\setup\setup_models.py" %*
set "EC=%ERRORLEVEL%"
popd
if "%~1"=="--nopause" exit /b %EC%
echo.
pause
exit /b %EC%
