@echo off
setlocal
cd /d "%~dp0.."
D:\IsaacLab\isaaclab.bat -p scripts\manual_amr4wd_motion_test.py --headless %*
exit /b %ERRORLEVEL%
