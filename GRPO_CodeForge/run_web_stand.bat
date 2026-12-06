@echo off
title GRPO CodeForge web stand
cd /d "%~dp0"
echo Starting the stand on http://0.0.0.0:8000 ...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" web_stand\app.py
) else (
    python web_stand\app.py
)
pause
