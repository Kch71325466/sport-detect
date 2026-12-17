@echo off
setlocal
cd /d "%~dp0\.."
for /d %%D in ("dist\*") do (
    for %%F in ("%%~fD\*.exe") do (
        start "" /D "%%~dpF" "%%~fF"
        exit /b 0
    )
)
if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] .venv not found. Please install dependencies first.
    pause
    exit /b 1
)
if not exist "backend\models\pose_landmarker_full.task" (
    echo [INIT] Downloading pose and age models...
    ".venv\Scripts\python.exe" backend\tools\download_models.py
)
start "" /D "%CD%" ".venv\Scripts\pythonw.exe" "desktop\main.py"
exit /b 0
