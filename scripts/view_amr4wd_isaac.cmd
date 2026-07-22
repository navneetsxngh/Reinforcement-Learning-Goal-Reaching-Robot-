@echo off
setlocal
cd /d "%~dp0.."
D:\IsaacLab\isaaclab.bat -p scripts\view_amr4wd_isaac.py --real_time --hold_seconds 300
exit /b %ERRORLEVEL%
