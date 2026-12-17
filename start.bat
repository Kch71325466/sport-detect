@echo off
setlocal
cd /d "%~dp0"
for /d %%D in ("dist\*") do (
    for %%F in ("%%~fD\*.exe") do (
        start "" /D "%%~dpF" "%%~fF"
        exit /b 0
    )
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" /D "%~dp0" ".venv\Scripts\pythonw.exe" "desktop\main.py"
    exit /b 0
)
echo [ERROR] Desktop executable and .venv not found.
pause
exit /b 1
