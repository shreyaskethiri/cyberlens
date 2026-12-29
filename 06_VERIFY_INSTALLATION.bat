@echo off
setlocal
pushd "%~dp0"
set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYEXE%" (
    echo [FAIL] Virtual environment not found. Run 02_INSTALL.bat first.
    popd
    if "%~1"=="--nopause" exit /b 1
    pause
    exit /b 1
)
"%PYEXE%" "%~dp0scripts\setup\verify_installation.py" %*
set "EC=%ERRORLEVEL%"
popd
if "%~1"=="--nopause" exit /b %EC%
echo.
pause
exit /b %EC%
