@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\pyinstaller.exe" (
    echo [ERROR] PyInstaller not installed in .venv.
    pause
    exit /b 1
)
if not exist "desktop\app.ico" (
    ".venv\Scripts\python.exe" desktop\make_icon.py
)
echo Building standalone Windows desktop app...
".venv\Scripts\pyinstaller.exe" --clean --noconfirm deploy\build_desktop.spec
if %ERRORLEVEL% NEQ 0 (
    echo [FAILED] Build failed. Check logs above.
    pause
    exit /b 1
)
for /d %%D in ("dist\*") do (
    if exist ".env.example" copy /Y ".env.example" "%%~fD\.env.example" >nul
    echo [DONE] Built app in: %%~fD
)
pause
