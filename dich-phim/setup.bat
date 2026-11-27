@echo off
if not exist venv python -m venv venv
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Xong. Mo file .env bang Notepad, dan API key vao, sau do chay run.bat
pause
