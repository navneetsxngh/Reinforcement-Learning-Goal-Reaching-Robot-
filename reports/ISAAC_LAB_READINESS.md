# Isaac Lab readiness evidence

## Verified simulation stack

- Isaac Sim 5.1.0 and Isaac Lab 2.3.2 on remote Windows GPU host.
- NVIDIA RTX 5070 Ti Laptop GPU, 12 GB VRAM; CUDA execution verified.
- RSL-RL PPO integration verified with an official Isaac Lab Cartpole smoke run.
- Project physical task uses imported `assets/diff_drive_robot.usd`, PhysX ground contact, two wheel joints, and bounded differential wheel torque commands.

## Project-specific smoke test

`reports/isaac_lab_smoke_results.json` confirms policy observation shape `[4, 5]`, detected wheel joints, non-zero wheel speeds, and non-zero base displacement.

## Final randomized training

Training used 32 parallel Isaac Lab environments for 400 PPO iterations:

- 614,400 environment transitions;
- fixed seed `20260716`;
- physical differential-drive robot in PhysX;
- independent left/right motor-gain randomization `0.80–1.20`;
- action-lag randomization `alpha=0.55–0.75`;
- observation noise `std=0.007` and persistent observation bias `std=0.010`.

Checkpoint and TensorBoard event file: `logs/isaac_lab_rsl_rl/2026-07-16_15-31-44/`.

## Nominal held-out evaluation

Twenty deterministic seeds `91000–91019`, never used during training:

- **18/20 successes (90%)**;
- **0 boundary failures**;
- mean terminal distance **0.321 m**;
- mean episode length **190.95 steps**.

Full trajectories and outcomes: `reports/isaac_lab_20_unseen_episodes.json`.

Visible trajectory proof: `reports/isaac_lab_20_unseen_episodes.png`.

## Harsher randomized evaluation

Twenty further unseen seeds `92000–92019` ran outside training motor/lag range:

- independent motor strengths `0.65–0.80`;
- action-lag alpha `0.82`;
- observation noise `0.018`;
- **20/20 successes**, **0 boundary failures**, mean terminal distance **0.176 m**.

Full stress record: `reports/isaac_lab_20_stress_episodes.json`.

## Exact claim supported

> A differential-drive PPO policy was trained and tested in NVIDIA Isaac Lab/Isaac Sim physics with motor asymmetry, action-lag, noise, and bias randomization. It achieved 18/20 nominal and 20/20 stress held-out simulated episodes.

## Claim not yet supported

Do **not** claim real-hardware sim-to-real success. Required physical proof still missing: calibration measurements, wheel-friction identification, sensor calibration, end-to-end latency, e-stop/watchdog trial, and 20 bounded real-robot episodes.

`hardware/README.md` and `scripts/analyze_hardware_calibration.py` provide the mandatory measurement and acceptance gate. No physical data is fabricated in this repository.

## View one episode in Isaac Sim GUI

Run on remote PC desktop, not SSH:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt `
  --episode_seed 91000 --real_time
```

## GitHub handoff checks

- Local test run after randomized Isaac Lab and hardware-calibration additions: `129 passed, 2 skipped`.
- Python syntax check passed for new Isaac Lab, visual, and calibration scripts.
- Git repository initialized locally.
- No non-ignored file exceeds GitHub's 95 MiB warning threshold.
- Trained checkpoints and TensorBoard logs remain intentionally ignored; keep them local or publish separately as a release artifact.
