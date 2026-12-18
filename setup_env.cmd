@echo off
rem =======================================
rem 1. Find a compatible Python interpreter
rem =======================================
setlocal
pushd "%~dp0" || exit /b 1
py -3.13 -c "import struct,sys; sys.exit(sys.version_info[:2] != (3,13) or struct.calcsize('P') != 8)" >nul 2>&1
if not errorlevel 1 goto launcher
rem Try PATH if the Windows launcher cannot start 64-bit Python 3.13.
set "HCF_PYTHON="
for /f "delims=" %%P in ('where.exe python.exe 2^>nul') do call :find_python "%%P"
if defined HCF_PYTHON goto pathpython

echo Python 3.13 ^(64-bit^) was not found.
echo Install the 64-bit Windows installer and select "Add python.exe to PATH".
echo https://www.python.org/downloads/release/python-3133/
echo Then open a new terminal or double-click setup_env.cmd again.
set "rc=2"
goto finish

rem ================================================
rem 2. Run the installer with the original arguments
rem ================================================
:launcher
rem Offline example: setup_env.cmd --wheelhouse D:\wheels
py -3.13 -B -X utf8 Code\setup_env.py %*
goto done

:pathpython
"%HCF_PYTHON%" -B -X utf8 Code\setup_env.py %*

:done
set "rc=%errorlevel%"

rem Restore the caller's directory and keep the exit code for automation.
:finish
popd
if "%~1"=="" pause
exit /b %rc%

rem =================================================
rem 3. Check PATH candidates and skip the Store alias
rem =================================================
:find_python
if defined HCF_PYTHON exit /b
if /i "%~1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" exit /b
"%~1" -c "import struct,sys; sys.exit(sys.version_info[:2] != (3,13) or struct.calcsize('P') != 8)" >nul 2>&1
if not errorlevel 1 set "HCF_PYTHON=%~1"
exit /b
