# Isaac Lab physical goal-reaching task

`direct_goal_env.py` is the executable Isaac Lab 2.3.2 task. It uses:

- `assets/diff_drive_robot.usd`, imported from the project URDF;
- a free-root PhysX articulation with two detected wheel joints;
- a five-value policy observation;
- bounded differential wheel torque control;
- randomized motor strength, action lag, and observation noise;
- RSL-RL PPO configuration in `rsl_rl_goal_cfg.py`.

Older `config.py`, `goal_reaching_task.py`, `train_isaac.py`, and
`evaluate_isaac.py` remain lightweight teaching/scaffold material. Use the
current scripts below for the verified Isaac Lab pipeline.

## Remote commands

Run on a computer with Isaac Sim 5.1 and Isaac Lab 2.3.2 installed:

```powershell
# Headless training
D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py `
  --headless --num_envs 32 --max_iterations 400

# Held-out evaluation
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --episodes 20 --seed_base 91000 `
  --checkpoint logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt

# Visible GUI episode; run from remote desktop, not SSH
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt `
  --episode_seed 91000 --real_time
```

## Direct task evidence check

Before reporting this as an Isaac Lab physics task, run this headless proof on
the remote machine. It records the exact USD file SHA-256, confirms the runtime
object is a `DirectRLEnv`, records five-feature observations, sends bounded
wheel-effort actions through PhysX, and fails if wheel velocity or root motion
is absent. Supplying the trained checkpoint also proves it loads through the
same RSL-RL inference path as evaluation.

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py `
  --headless --num_envs 4 --steps 96 `
  --checkpoint C:\Users\dhira\rl-goal-reaching\logs\isaac_lab_rsl_rl\2026-07-16_15-31-44\model_final.pt
```

Expected terminal marker:

```text
DIRECT_TASK_VERIFICATION_PASS=...\reports\isaac_lab_direct_task_verification.json
```

Keep generated JSON with evaluation reports. It proves Isaac runtime/task
integration, not real-hardware sim-to-real validation.

See `reports/ISAAC_LAB_READINESS.md` for measured evidence and exact claim
limits. The result is simulation-tested and sim-to-real prepared; it is not a
substitute for physical-robot calibration and safety validation.
