# Isaac Lab readiness evidence

## Verified remote stack

- Remote Windows 11 host: `dhira@192.168.0.27`.
- Isaac Sim 5.1.0, Isaac Lab 2.3.2, and NVIDIA RTX 5070 Ti Laptop GPU (12 GB VRAM).
- Project task is `src.isaac_lab.direct_goal_env.DiffDriveGoalEnv`: a real Isaac Lab `DirectRLEnv` with PhysX ground contact and `assets/diff_drive_robot.usd`.

## Direct-task runtime proof

Remote SSH run on 2026-07-16 produced
`reports/isaac_lab_direct_task_verification.json` with:

- `is_direct_rl_env: true`;
- exact USD SHA-256 `9abfe24e6d29b77dcea1817b08c11a0bc10aedfc604e827104dd89b6219d0b8f`;
- two wheel joints: `left_wheel_joint`, `right_wheel_joint`;
- finite policy observations with shape `[4, 5]`;
- bounded two-action control through PhysX;
- `0.878 m` maximum physical base displacement and non-zero wheel speed;
- final RSL-RL checkpoint loaded with finite `[4, 2]` policy actions.

## Final randomized PPO training

RSL-RL PPO trained the physical Isaac task for 400 iterations with 32 parallel
environments: 614,400 transitions, seed `20260716`.

- independent left/right motor gains: `0.80-1.20`;
- action-lag alpha: `0.55-0.75`;
- observation noise standard deviation: `0.007`;
- persistent observation bias standard deviation: `0.010`.

Checkpoint SHA-256:
`52b3f89d25ced1ecb05d031e39811a04f34d221d7b56b229ec7324dd9c3fd4ee`.

## Held-out Isaac Sim evaluation

Nominal, 20 deterministic never-trained seeds `91000-91019`:

- 18/20 success (90%);
- zero boundary failures;
- mean terminal distance `0.321 m`;
- mean episode length `190.95` steps.

Harder randomization, 20 further unseen seeds `92000-92019`:

- motor strengths `0.65-0.80` (outside training range);
- action-lag alpha `0.82` (outside training range);
- observation noise `0.018`;
- 20/20 success and zero boundary failures;
- mean terminal distance `0.176 m`.

Evidence files:

- `reports/isaac_lab_20_unseen_episodes.json`
- `reports/isaac_lab_20_stress_episodes.json`
- `reports/isaac_lab_20_unseen_episodes.png`
- `reports/isaac_lab_direct_task_verification.json`

## Export and deployment contract

`scripts/export_isaac_lab_policy.py` exported final RSL-RL actor to TorchScript
on both local and remote machines. It includes trained observation
normalization and verified eager-versus-TorchScript maximum absolute error `0.0`.

Important: policy output is normalized wheel effort, **not** `geometry_msgs/Twist`.
`src.ros2.policy_node.PolicyNode` refuses to silently put this output on
`/cmd_vel`. Deployment requires a calibrated low-level effort controller.

## Exact claim supported

> Differential-drive PPO policy trained and held-out evaluated in Isaac Lab/Isaac Sim PhysX with simulated motor asymmetry, action lag, observation noise, and bias. Nominal result: 18/20 success. Harder held-out result: 20/20 success.

## Claim not supported yet

Do not claim hardware-validated sim-to-real success or real-robot deployment
readiness. Physical evidence is absent: calibration rows, sensor calibration,
latency, independent e-stop/watchdog trials, calibrated effort-controller
integration, and 20 bounded real-robot episodes. See `hardware/README.md`.

## View a policy episode in Isaac Sim GUI

Run on remote PC desktop/RDP, not through SSH:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\diff_drive_goal_isaac_lab\2026-07-16_15-31-44\model_final.pt `
  --episode_seed 91000 --real_time
```

## GitHub handoff

Current local software checks: `139 passed, 2 skipped`. Source, USD asset,
evaluation reports, and visual trajectory are safe to commit. Checkpoints,
TensorBoard logs, and exported models are intentionally ignored; publish them
as a separate release artifact with the checkpoint SHA-256 if needed.
