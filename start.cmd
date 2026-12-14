@echo off
setlocal
cd /d "%~dp0"
title MiClipper

if exist ".venv\ready" goto run

set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo MiClipper needs Python 3.10 or newer.
  echo Install it with:  winget install -e --id Python.Python.3.12
  echo Then open this file again.
  pause
  exit /b 1
)

echo Setting up MiClipper. This happens once and takes a few minutes.
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
echo ok> ".venv\ready"

:run
set "PATH=%~dp0.venv\Scripts;%PATH%;%LOCALAPPDATA%\Microsoft\WinGet\Links"
where ffmpeg >nul 2>&1 && where ffprobe >nul 2>&1 && goto launch
echo MiClipper needs ffmpeg, the free tool that cuts the video.
choice /m "Install it now with winget"
if errorlevel 2 exit /b 1
winget install -e --id Gyan.FFmpeg
where ffmpeg >nul 2>&1 && goto launch
echo Close this window and open start.cmd again to finish.
pause
exit /b 0

:launch
".venv\Scripts\python.exe" -m app.launch
if errorlevel 1 pause
exit /b

:failed
echo.
echo Setup did not finish. Check your internet connection and open start.cmd again.
pause
exit /b 1
