@echo off
setlocal
cd /d "%~dp0.."
set "NUM_ENVS=%~1"
if "%NUM_ENVS%"=="" set "NUM_ENVS=16"
del /q reports\latest_amr4wd_training.json reports\isaac_lab_training_error.txt 2>nul

echo Verifying amr4wd_body_twist_v1 manual motion before PPO...
call D:\IsaacLab\isaaclab.bat -p scripts\manual_amr4wd_motion_test.py --headless --output artifacts/verification/manual_motion.json
if errorlevel 1 exit /b 1

echo Running seeded 16-environment random-policy smoke...
call D:\IsaacLab\isaaclab.bat -p scripts\isaac_lab_smoke.py --headless --num_envs 16 --steps 240 --action_mode random --seed 20260716 --output artifacts/verification/random_policy_smoke.json
if errorlevel 1 exit /b 1

echo Starting full PPO with %NUM_ENVS% environments...
call D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py --headless --num_envs %NUM_ENVS% --max_iterations 1600 --seed 20260716 > reports\amr4wd_full_training.log 2>&1
set "TRAIN_EXIT=%ERRORLEVEL%"
echo %TRAIN_EXIT%>reports\amr4wd_full_training.exitcode
if not "%TRAIN_EXIT%"=="0" exit /b %TRAIN_EXIT%
echo AMR4WD_FULL_TRAINING_PASS
endlocal
