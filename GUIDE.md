# RL Goal-Reaching Robot guide

This repository is a learning project and verified Isaac Lab simulation project.
It does **not** yet prove hardware-validated sim-to-real transfer. Keep those
claims separate.

## 1. Machines and roles

| Machine | Role | Verified status |
|---|---|---|
| Local Windows PC | Chapters, notebooks, Gymnasium work, tests, reports, GitHub handoff | Project copy: `C:\Users\Lenovo\Desktop\Reinforcement Learning Project` |
| Remote Windows GPU PC | Isaac Sim GUI, Isaac Lab physics, RSL-RL training and evaluation | `dhira@192.168.0.27`, project: `C:\Users\dhira\rl-goal-reaching` |

Remote stack used for project evidence:

- Windows host; not Linux, WSL2, or tmux.
- Isaac Sim 5.1.0 at `C:\isaacsim`.
- Isaac Lab 2.3.2 at `D:\IsaacLab`.
- NVIDIA RTX 5070 Ti Laptop GPU, 12 GB VRAM.
- RSL-RL PPO.

Use PowerShell commands below. SSH gives remote Windows command shell, not
Linux shell. Do not use Linux-only commands such as `tmux`, `ssh-copy-id`,
`scp remote:~/...`, `./isaaclab.sh`, or `sudo` on this host.

## 2. Repository map

```text
Chapters/       RL theory source
Notebooks/      interactive learning notebooks
PDFs/           rendered learning chapters
src/            Gymnasium, safety, ROS 2, and Isaac Lab code
src/isaac_lab/  executable Isaac Lab 2.3.2 task and RSL-RL configuration
scripts/        training, evaluation, visualization, export, and analysis tools
assets/         robot URDF/USD and learning figures
reports/        simulation evidence and plots
hardware/       real-robot calibration template and safety acceptance gate
tests/          automated local tests
logs/           TensorBoard logs and checkpoints; intentionally ignored by Git
models/         Gymnasium model outputs; intentionally ignored by Git
```

Read `src/isaac_lab/README.md` for exact Isaac task commands and
`reports/ISAAC_LAB_READINESS.md` for current evidence and claim limits.

## 3. Local setup and checks

Run in local project folder:

```powershell
cd 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
.\RLenv\Scripts\Activate.ps1
python -m pytest tests -q
```

Current verified result: `129 passed, 2 skipped`. Skipped tests require optional
PyBullet; PyBullet is not required for Isaac Lab training.

Run lightweight Gymnasium PPO locally or remotely without Isaac Lab:

```powershell
python -m scripts.train --total-timesteps 200000 --seed 0
python -m scripts.evaluate --model models\ppo_final --episodes 20 --json reports\eval.json
```

These commands use lightweight Gymnasium environment. They are not Isaac
Sim/Isaac Lab training.

## 4. Connect to remote Windows PC

From local PowerShell:

```powershell
ssh dhira@192.168.0.27
```

After connection:

```powershell
cd C:\Users\dhira\rl-goal-reaching
nvidia-smi
```

`nvidia-smi` should show remote NVIDIA GPU. Run long headless Isaac jobs from
remote PowerShell or use Windows task/process method already set up on that PC;
do not rely on Linux `tmux` instructions.

## 5. Isaac Lab training and evaluation

Run commands on remote PC from `C:\Users\dhira\rl-goal-reaching`.

```powershell
# New headless training run.
D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py `
  --headless --num_envs 32 --max_iterations 400 --seed 20260716

# Nominal 20 held-out simulated episodes.
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --episodes 20 --seed_base 91000 `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt

# Harder 20 held-out simulated episodes, outside selected training ranges.
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --episodes 20 --seed_base 92000 `
  --motor_strength_min 0.65 --motor_strength_max 0.80 `
  --action_lag_alpha 0.82 --observation_noise_std 0.018 `
  --output reports\isaac_lab_20_stress_episodes.json `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt
```

Verified final run:

- 32 parallel environments, 400 PPO iterations, 614,400 transitions.
- Training randomization: independent wheel gains 0.80-1.20, action lag
  alpha 0.55-0.75, observation noise 0.007, persistent bias 0.010.
- Nominal held-out seeds 91000-91019: 18/20 successes, no boundary failures.
- Harder held-out seeds 92000-92019: 20/20 successes, no boundary failures.

Evidence files:

- `reports/isaac_lab_20_unseen_episodes.json`
- `reports/isaac_lab_20_unseen_episodes.png`
- `reports/isaac_lab_20_stress_episodes.json`
- `reports/isaac_lab_smoke_results.json`
- `reports/latest_isaac_lab_training.json`

## 6. View Isaac Sim GUI

SSH cannot display remote Windows Isaac Sim GUI. Sign in to remote PC through
its desktop session, then run PowerShell:

```powershell
cd C:\Users\dhira\rl-goal-reaching
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt `
  --episode_seed 91000 --real_time
```

This opens Isaac Sim and plays one deterministic held-out episode. Close window
when finished. Portable visual result:

```powershell
Start-Process reports\isaac_lab_20_unseen_episodes.png
```

## 7. TensorBoard through SSH

Start TensorBoard on remote PC:

```powershell
cd C:\Users\dhira\rl-goal-reaching
D:\IsaacLab\_isaac_sim\python.bat -m tensorboard.main `
  --logdir logs\isaac_lab_rsl_rl --port 6006
```

From another local PowerShell window:

```powershell
ssh -L 6006:localhost:6006 dhira@192.168.0.27
```

Keep tunnel open. Browse `http://localhost:6006` locally.

## 8. Copy evidence from remote to local

Run from local PowerShell:

```powershell
$remote = 'dhira@192.168.0.27:C:/Users/dhira/rl-goal-reaching'
$local = 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'

scp "$remote/reports/isaac_lab_20_unseen_episodes.json" "$local/reports/"
scp "$remote/reports/isaac_lab_20_stress_episodes.json" "$local/reports/"
scp "$remote/reports/latest_isaac_lab_training.json" "$local/reports/"
scp "$remote/logs/isaac_lab_rsl_rl/2026-07-16_15-31-44/model_final.pt" "$local/logs/isaac_lab_rsl_rl/2026-07-16_15-31-44/"
```

Create local destination folders first if absent. Checkpoint and TensorBoard logs
are intentionally Git-ignored. Keep local backup or publish them as GitHub
Release artifact; do not add them blindly to source control.

## 9. Physical sim-to-real gate

Current evidence supports statement:

> Differential-drive PPO policy trained and tested in NVIDIA Isaac Lab/Isaac
> Sim physics with motor asymmetry, action-lag, noise, and bias randomization.

It does **not** support real-hardware sim-to-real claim. Before that claim,
follow `hardware/README.md` and collect real measurements in
`hardware/calibration_measurements.csv`:

```powershell
python scripts\analyze_hardware_calibration.py `
  --input hardware\calibration_measurements.csv `
  --output reports\hardware_calibration_summary.json
```

Required proof includes at least 20 calibration runs, physical e-stop and
watchdog tests, identified randomization ranges, and at least 20 bounded
physical goal-reaching episodes. Never fabricate data.

## 10. GitHub handoff

Run locally before first commit:

```powershell
cd 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
python -m pytest tests -q
git status
git add .
git commit -m "feat: add Isaac Lab differential-drive PPO evidence"
```

Review `git status` before `git add .`. Do not commit `RLenv/`, TensorBoard logs,
model checkpoints, Isaac caches, or exported model binaries. `.gitignore` keeps
generated files out by default.

Repository ready to publish as documented simulation-tested project. Keep claim
wording in `reports/ISAAC_LAB_READINESS.md` unchanged until hardware acceptance
gate passes.
