@echo off
setlocal
cd /d "%~dp0.."
call D:\IsaacLab\isaaclab.bat -p scripts\verify_amr4wd_isaac.py --headless > reports\amr4wd_isaac_verification.log 2>&1
exit /b %ERRORLEVEL%
