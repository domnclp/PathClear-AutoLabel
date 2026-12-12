@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python select_images.py %*
pause
