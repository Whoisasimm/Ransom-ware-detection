@echo off
echo === Ransomware Attack Detection ===

REM Install dependencies if needed
pip install -r requirements.txt

echo.
echo Starting application...
python Main.py
pause