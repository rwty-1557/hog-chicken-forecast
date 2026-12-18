@echo off
rem ===================================================
rem 1. Locate the environment relative to this launcher
rem ===================================================
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_env.cmd first.
    set "rc=2"
    goto finish
)

rem ==================================================
rem 2. Run the proposed model for the selected markets
rem ==================================================
rem Example: run_forecast.cmd --target all --smoke
".venv\Scripts\python.exe" -B -X utf8 "Code\Final_Predict.py" %*
set "rc=%errorlevel%"
rem Pause on a double-click so the output paths stay visible.
:finish
popd
if "%~1"=="" pause
exit /b %rc%
