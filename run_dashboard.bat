@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 goto no_python

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto setup_failed
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto setup_failed

".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto run_failed
goto end

:no_python
echo Python was not found. Install Python 3.12 and enable "Add python.exe to PATH".
goto failed

:setup_failed
echo Could not create the environment or install dependencies.
goto failed

:run_failed
echo The dashboard exited with an error. Read the message above.
goto failed

:failed
pause
exit /b 1

:end
endlocal
