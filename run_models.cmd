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
rem 2. Forward row, table and market selections to Compare.py
rem =========================================================
rem Example: run_models.cmd --row T4-25 T5-07
".venv\Scripts\python.exe" -B -X utf8 "Code\Compare.py" %*
set "rc=%errorlevel%"
rem Keep the Python exit code when returning to the caller's directory.
:finish
popd
if "%~1"=="" pause
exit /b %rc%
