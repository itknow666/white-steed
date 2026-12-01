@echo off
rem Wrapper for tools/project.py. Usage: run.cmd check-env
rem PATH python.exe may be the Microsoft Store stub (0 bytes), which fails silently,
rem so always use the project environment.
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [run.cmd] project environment not found: %PY%
    echo [run.cmd] run: pwsh -File environment\setup_windows.ps1 -CpuOnly
    exit /b 1
)
"%PY%" "%~dp0tools\project.py" %*
exit /b %ERRORLEVEL%
