@echo off
rem Milky launcher for Windows: double-click to run.
rem First run creates .venv and installs dependencies; later runs start straight away.
rem Any arguments are passed through, e.g.  Milky.bat --audio --gpu
setlocal
cd /d "%~dp0"

set "VENV=%~dp0.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "CHECK=import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"

if exist "%VPY%" "%VPY%" -c "%CHECK%" >nul 2>&1 && goto :deps

call :findpy
if not defined PY call :installpy
if not defined PY goto :nopython

echo Setting up Milky (first run only)...
if exist "%VENV%" rmdir /s /q "%VENV%"
%PY% -m venv "%VENV%" || goto :venvfail

:deps
fc /b requirements.txt "%VENV%\.milky-req" >nul 2>&1 && goto :run
echo Installing Milky's dependencies...
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt || goto :pipfail
copy /y requirements.txt "%VENV%\.milky-req" >nul

:run
"%VPY%" milky.py %*
if errorlevel 1 goto :fail
exit /b 0

rem ---- find a Python 3.10+ (py launcher, PATH, then default install dirs) ----
:findpy
py -3 -c "%CHECK%" >nul 2>&1 && (set "PY=py -3" & exit /b)
python -c "%CHECK%" >nul 2>&1 && (set "PY=python" & exit /b)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do (
    if exist "%%D\python.exe" "%%D\python.exe" -c "%CHECK%" >nul 2>&1 && set PY="%%D\python.exe"
)
exit /b

:installpy
echo.
echo Milky needs Python 3.10 or newer, and none was found.
where winget >nul 2>&1 || exit /b
choice /c YN /m "Install Python 3.13 now with winget"
if errorlevel 2 exit /b
winget install -e --id Python.Python.3.13 --accept-package-agreements --accept-source-agreements
call :findpy
exit /b

:nopython
echo.
echo Install Python from https://www.python.org/downloads/ then run Milky.bat again.
start "" https://www.python.org/downloads/
goto :fail

:venvfail
echo.
echo Could not create the virtual environment in "%VENV%".
goto :fail

:pipfail
echo.
echo Installing dependencies failed - see the messages above.
echo Check your internet connection, then run Milky.bat again.
goto :fail

:fail
echo.
pause
exit /b 1
