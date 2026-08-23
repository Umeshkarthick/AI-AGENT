@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found: .venv\Scripts\python.exe
    echo Create it with: py -m venv .venv
    exit /b 1
)

".venv\Scripts\python.exe" main.py
exit /b %ERRORLEVEL%
