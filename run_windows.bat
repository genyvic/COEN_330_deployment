@echo off
rem Starts the Power-saver check app.
rem The first time, it installs the Python libraries it needs (1 to 2 minutes).

cd /d "%~dp0deployment"

if not exist .venv\installed.txt (
    echo First start: installing what the app needs...
    python -m venv .venv || goto no_python
    .venv\Scripts\python -m pip install --quiet -r requirements-app.txt || goto install_failed
    echo ok > .venv\installed.txt
)

start "" .venv\Scripts\pythonw desktop_app.py
exit /b

:no_python
echo.
echo Python 3 is needed. Install it from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" during the install), then run this file again.
pause
exit /b

:install_failed
echo.
echo The install didn't work. Check your internet connection and run this file again.
rmdir /s /q .venv
pause
