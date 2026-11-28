@echo off
rem FlatHunt one-click start for Windows. Double-click this file.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title FlatHunt

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython

if not exist ".venv\Scripts\python.exe" (
  echo Setting up FlatHunt for the first time. This takes 2-3 minutes...
  %PY% -m venv .venv
  if errorlevel 1 goto fail
)

".venv\Scripts\python.exe" -c "import fastapi, uvicorn, openai, httpx" >nul 2>nul
if errorlevel 1 (
  echo Installing the parts FlatHunt needs...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt
  if errorlevel 1 goto fail
)

".venv\Scripts\python.exe" scripts\launch.py
if errorlevel 1 goto fail
goto end

:nopython
echo.
echo Python is not installed.
echo 1. Download it from https://www.python.org/downloads/
echo 2. In the installer, tick "Add python.exe to PATH".
echo 3. Double-click start_windows.bat again.
echo.
pause
exit /b 1

:fail
echo.
echo Something went wrong. Read the message above, or see docs\QUICKSTART.md (Troubleshooting).
echo.
pause
exit /b 1

:end
pause
