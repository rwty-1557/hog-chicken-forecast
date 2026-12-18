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

rem =========================================================
rem 2. Calculate and check group and channel explanations
rem =========================================================
rem No arguments: replay stored responses for both markets.
rem Example: run_explain.cmd --target all --rebuild
".venv\Scripts\python.exe" -B -X utf8 "Code\Explain.py" %*
set "rc=%errorlevel%"
rem Keep the Python exit code when returning to the caller's directory.
:finish
popd
if "%~1"=="" pause
exit /b %rc%
