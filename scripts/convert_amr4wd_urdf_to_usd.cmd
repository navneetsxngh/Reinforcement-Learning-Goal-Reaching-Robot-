@echo off
setlocal
cd /d "%~dp0.."
call D:\IsaacLab\isaaclab.bat -p scripts\convert_amr4wd_urdf_to_usd.py --headless --force > reports\amr4wd_conversion.log 2>&1
exit /b %ERRORLEVEL%
