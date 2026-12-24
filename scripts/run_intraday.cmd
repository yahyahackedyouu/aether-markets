@echo off
cd /d C:\Users\aland\Desktop\aether-markets
"C:\Python312\python.exe" engine\live_intraday.py >> data\intraday_loop.log 2>&1
