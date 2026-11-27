@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r session3_plus\requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X utf8 session3_plus\compare.py %*
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X utf8 session3_plus\compare_refresh.py %*
exit /b %errorlevel%
