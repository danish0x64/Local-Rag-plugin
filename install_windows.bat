@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.10-3.12 is required. Install from https://www.python.org/downloads/
  pause
  exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check Python version and internet connectivity.
  pause
  exit /b 1
)
echo.
echo Installed. Run test_install.bat, then configure mcp.json using the README.
pause
