@echo off
rem Salty Stadium launcher: double-click to open the window with every local run and test.
rem Finds Python 3.11+ (with tkinter); offers to install it if none is found.
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "CHECK=import sys, tkinter; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
set "PYEXE="

for %%C in ("py -3" "python" "python3") do (
  if not defined PYEXE (
    %%~C -c "!CHECK!" >nul 2>&1 && for /f "delims=" %%P in ('%%~C -c "import sys; print(sys.executable)"') do set "PYEXE=%%P"
  )
)
for %%D in ("%LOCALAPPDATA%\Programs\Python\Python313" "%LOCALAPPDATA%\Programs\Python\Python312" "%LOCALAPPDATA%\Programs\Python\Python311" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%ProgramFiles%\Python313" "%ProgramFiles%\Python312" "%ProgramFiles%\Python311") do (
  if not defined PYEXE if exist "%%~D\python.exe" (
    "%%~D\python.exe" -c "!CHECK!" >nul 2>&1 && set "PYEXE=%%~D\python.exe"
  )
)

if not defined PYEXE (
  echo.
  echo  Salty Stadium needs Python 3.11 or newer, and none was found on this PC.
  echo.
  choice /c YN /m "  Install Python 3.12 for your user now (uses winget, about 30 MB)"
  if errorlevel 2 goto nopython
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  if not defined PYEXE goto nopython
)

set "PYW=%PYEXE:python.exe=pythonw.exe%"
if not exist "%PYW%" set "PYW=%PYEXE%"
start "" "%PYW%" "%~dp0launcher\launcher.pyw"
exit /b 0

:nopython
echo.
echo  Install Python 3.12 from https://www.python.org/downloads/ (tick "Add python.exe to PATH"),
echo  then double-click Salty Stadium.bat again.
pause
exit /b 1
