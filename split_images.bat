@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python split_images.py %*
pause
