# AMR4WD execution guide

## Verified run

Remote execution completed on 2026-07-17. Final evidence is copied locally under
`artifacts/remote_final`, `models/remote_final`, and `exported_models/remote_final`.
Use SSH commands only while both machines are reachable; GUI viewing still
requires the remote Windows desktop/RDP session.

## Machines

- Local source copy: `C:\Users\Lenovo\Desktop\Reinforcement Learning Project`
- Remote GPU copy: `C:\Users\dhira\rl-goal-reaching-body-twist-v1`
- Remote login: `ssh dhira@192.168.0.27`
- Remote stack: Isaac Sim 5.1, Isaac Lab 2.3.2, RSL-RL, RTX 5070 Ti Laptop GPU (12 GB)

Twelve GB VRAM is a constrained configuration. Start with 16–32 environments and increase only after checking GPU memory.

## Verify source locally

```powershell
cd 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
.\RLenv\Scripts\python.exe scripts\verify_isaac_task_registration.py `
  --output artifacts\verification\task_registration.json
.\RLenv\Scripts\python.exe -m pytest -q
```

Canonical registered task ID is
`Isaac-AMR4WD-Navigation-Direct-v0`. Static registration verification proves
the Gym specification and Isaac Lab 2.3.2 string entry points without loading
Isaac. It does not replace the runtime gate.

PyBullet is optional. Isaac Lab training does not require it.

## Manual source transfer when SSH is unavailable

Build source-only bundle locally:

```powershell
cd 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
.\RLenv\Scripts\python.exe scripts\build_remote_handoff.py
```

Copy `artifacts\handoff\amr4wd_remote_source.zip` by USB, shared drive or another
user-controlled method. Extract into a new remote folder. Do not overwrite existing
logs or checkpoints. Manifest beside ZIP and `HANDOFF_MANIFEST.json` inside ZIP
contain SHA-256 hashes.

Use `artifacts\handoff\amr4wd_remote_source.manifest.json` for current archive
size, source count and SHA-256. Do not copy a hash from older documentation.

## Remote smoke and proof

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1

D:\IsaacLab\isaaclab.bat -p scripts\isaac_lab_smoke.py `
  --headless --num_envs 16 --steps 240 --action_mode random --seed 20260716

D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py `
  --headless --num_envs 4 --steps 96
```

The smoke report must show observation width 13 and exactly four AMR wheel joints.
The direct-task report must also show `gym_make_used=true`, the canonical task
ID, and requested headless/viewer launch mode.

Complete motion and parallel-environment acceptance after checkpoint exists:

```powershell
scripts\run_amr4wd_acceptance.cmd <model_final.pt>
```

## Train

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py `
  --headless --num_envs 32 --max_iterations 1600 --seed 20260716
```

Checkpoints are saved under:

```text
logs\isaac_lab_rsl_rl\amr4wd_navigation_isaac_lab\<timestamp>\
```

Select best periodic/final checkpoint using identical held-out seeds:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_checkpoint_validation_sweep.ps1 `
  -LogDirectory "logs\isaac_lab_rsl_rl\amr4wd_navigation_isaac_lab\<timestamp>" `
  -NominalEpisodes 40
```

The curriculum begins in open field and reaches six obstacles. Evaluation always samples one through six. Each reset changes starts, goals, active dimensions, placement, friction, motor strength, lag, and observation noise.

## TensorBoard through SSH

Remote:

```powershell
D:\IsaacLab\_isaac_sim\python.bat -m tensorboard.main `
  --logdir C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl --port 6006
```

Local tunnel:

```powershell
ssh -L 6006:localhost:6006 dhira@192.168.0.27
```

Open `http://localhost:6006`.

## Evaluate and plot

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --checkpoint models\isaac_lab\best_model.pt --episodes 20 --nominal_episodes 100 `
  --seed_base 99000 `
  --max_retries_per_test 3 --min_nominal_success_rate 0.90 `
  --artifacts_dir artifacts\evaluation `
  --output artifacts\evaluation\detailed_episodes.json

D:\IsaacLab\_isaac_sim\python.bat scripts\plot_isaac_lab_evaluation.py `
  --report artifacts\evaluation\detailed_episodes.json `
  --output artifacts\evaluation\trajectories.png
```

Reported metrics: first-attempt/retry/persistent-failure rates, separate unseen
empty-world success, collision, timeout, time-to-goal, path length, reward,
duration, and path efficiency. The dashed “planned” line is an obstacle-aware A*
evaluation reference. It never controls the learned policy.

## View in Isaac Sim

SSH cannot display the remote Windows GUI. Log into the remote desktop, open PowerShell, and run:

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint models\isaac_lab\best_model.pt --episode_seed 91000 --real_time --hold_seconds 180
```

The robot acts autonomously. There are no keyboard drive controls in policy playback. Green cylinder = goal; gray blocks = randomized obstacles.

## Record one policy episode

Create one MP4 using Isaac Lab 2.3's official Gymnasium `RecordVideo` pattern.
Script enables cameras before AppLauncher, requests `rgb_array`, runs one
deterministic maximum-obstacle episode, closes encoder, then rejects missing,
ambiguous, non-MP4, or smaller-than-threshold output.

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1
D:\IsaacLab\isaaclab.bat -p scripts\record_isaac_lab_policy.py `
  --headless `
  --checkpoint models\isaac_lab\best_model.pt `
  --episode_seed 91000 `
  --video_length 480
```

Successful run prints `VIDEO_RECORDING_PASS` and creates:

- `artifacts/evaluation/videos/best_policy/seed_<seed>_<timestamp>/*.mp4`
- `artifacts/evaluation/best_policy_video.json`

No MP4 or failed report means no video evidence. Do not substitute a viewport
screenshot for policy-video proof; screenshot support remains in
`verify_isaac_lab_direct_task.py` for rendered task verification.

## Export

```powershell
D:\IsaacLab\_isaac_sim\python.bat scripts\export_isaac_lab_policy.py `
  --checkpoint models\isaac_lab\best_model.pt
```

The exported actor consumes 13 values and outputs normalized body linear/yaw velocity under `amr4wd_body_twist_v1`. Deployment clips and scales once to physical `[v, omega]` before publishing `/cmd_vel`; a stale-sensor watchdog, velocity limits, and hardware e-stop remain mandatory.

## Copy trained artifacts to local PC

```powershell
$remote = 'dhira@192.168.0.27:C:/Users/dhira/rl-goal-reaching-body-twist-v1'
$local = 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
scp "$remote/logs/isaac_lab_rsl_rl/amr4wd_navigation_isaac_lab/<timestamp>/model_final.pt" "$local/logs/isaac_lab_rsl_rl/amr4wd_navigation_isaac_lab/<timestamp>/"
scp "$remote/reports/amr4wd_20_unseen_episodes.json" "$local/reports/"
scp "$remote/reports/amr4wd_20_unseen_episodes.png" "$local/reports/"
scp "$remote/reports/latest_amr4wd_training.json" "$local/reports/"
```

## Hardware gate

No simulation result proves physical safety. Follow `hardware/README.md`, calibrate wheel geometry and latency, verify hardware e-stop/watchdog, and complete bounded physical trials before claiming sim-to-real validation.

## Completed run summary

All simulation checklist items completed on 2026-07-17: current manual motion,
random smoke, 1/4/16 environment gates, 1,600 PPO iterations, best-checkpoint
selection, 120-scenario evaluation, retry proof, viewport captures, policy video,
TorchScript export, local artifact copy, and final acceptance. Only hardware and
dense-obstacle robustness work remains.

## Bounded automatic improvement

`scripts/auto_improve_isaac.py` can run a headless PPO continuation, evaluate
current and candidate checkpoints on identical held-out seeds, keep only an
improved candidate, then open another visible simulation. Navigation failures
become PPO experience during training. Software crashes are logged and retried;
evaluation never updates policy weights.

```powershell
D:\IsaacLab\_isaac_sim\python.bat scripts\auto_improve_isaac.py `
  --cycles 1 --iterations_per_cycle 100 --num_envs 32 `
  --stress_episodes 8 --nominal_episodes 20 `
  --minimum_nominal_success 0.90 `
  --viewer_obstacle_mode random --viewer_hold_seconds 3600
```

Progress and failure state: `artifacts/auto_improve/state.json`. Per-cycle
training/evaluation logs remain under `artifacts/auto_improve/cycle_*`. Remove
neither current best model nor its policy contract while loop runs.
