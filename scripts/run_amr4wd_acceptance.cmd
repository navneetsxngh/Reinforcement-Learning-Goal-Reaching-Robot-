@echo off
setlocal
cd /d "%~dp0.."

if "%~1"=="" (
  echo Usage: scripts\run_amr4wd_acceptance.cmd ^<checkpoint.pt^>
  exit /b 2
)

set "CHECKPOINT=%~1"
if not exist "%CHECKPOINT%" (
  echo Checkpoint not found: %CHECKPOINT%
  exit /b 2
)

call D:\IsaacLab\_isaac_sim\python.bat scripts\validate_policy_contract.py "%CHECKPOINT%"
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\manual_amr4wd_motion_test.py --headless
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\isaac_lab_smoke.py --headless --num_envs 16 --steps 240 --action_mode random --seed 20260716 --output artifacts/verification/random_policy_smoke.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_retry_reproducibility.py --headless --num_envs 4 --seed 20260716 --max_retries_per_test 3 --output artifacts/verification/forced_retry_reproducibility.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --num_envs 1 --steps 120 --checkpoint "%CHECKPOINT%" --output artifacts/verification/direct_task_1_env_rendered.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --num_envs 4 --steps 120 --checkpoint "%CHECKPOINT%" --output artifacts/verification/direct_task_4_envs_rendered.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --headless --num_envs 16 --steps 240 --checkpoint "%CHECKPOINT%" --output artifacts/verification/direct_task_16_envs_headless.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py --headless --checkpoint "%CHECKPOINT%" --episodes 20 --nominal_episodes 100 --max_retries_per_test 3 --min_nominal_success_rate 0.90 --output artifacts/evaluation/detailed_episodes.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\_isaac_sim\python.bat scripts\plot_isaac_lab_evaluation.py --report artifacts/evaluation/detailed_episodes.json --output artifacts/evaluation/trajectories.png
if errorlevel 1 exit /b 1

call D:\IsaacLab\isaaclab.bat -p scripts\record_isaac_lab_policy.py --headless --checkpoint "%CHECKPOINT%" --episode_seed 91000 --video_length 480 --output_dir artifacts/evaluation/videos/best_policy --report artifacts/evaluation/best_policy_video.json
if errorlevel 1 exit /b 1

call D:\IsaacLab\_isaac_sim\python.bat scripts\validate_acceptance_artifacts.py --checkpoint "%CHECKPOINT%" --minimum_nominal_success 0.90 --output artifacts/verification/acceptance_summary.json
if errorlevel 1 exit /b 1

echo AMR4WD acceptance suite passed.
exit /b 0
