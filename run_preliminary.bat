@echo off
setlocal
cd /d "%~dp0"
py -B -u run_preliminary.py %*
exit /b %errorlevel%
