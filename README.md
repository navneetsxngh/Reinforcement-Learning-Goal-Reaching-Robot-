# AMR4WD Reinforcement-Learning Navigation

This project trains one robot: **`amr4wd_research_platform`**, a four-wheel skid-steer research AMR with LiDAR, RGB-D camera, IMU, and Jetson-class compute. No legacy simulation robot is supported.

The production task runs in NVIDIA Isaac Lab. PPO learns normalized body linear/yaw velocity while every episode randomizes the robot pose, goal, obstacle layout, motor response, sensor error, and friction.

```text
13-value observation -> PPO -> normalized [v, omega] -> four wheel velocity targets
        ^                                                            |
        +----------- PhysX motion, reward, collision, reset <---------+
```

## Verified status

| Area | Status |
|---|---|
| Canonical URDF/USD | AMR4WD only; four driven wheels and LiDAR/camera/IMU frames |
| Isaac runtime | Isaac Sim 5.1 + Isaac Lab 2.3.2 + RSL-RL 5.0.1 on RTX 5070 Ti Laptop GPU |
| Environment runtime | Registered Gym task passed rendered 1/4-env and headless 16-env gates; independent reset and finite tensors verified |
| PPO training | 1,600 iterations, 32 environments, 2,457,600 environment steps; `model_900.pt` selected as best |
| Held-out evaluation | 95/100 unseen nominal goals first-attempt; 86.67% across 120 nominal/stress/obstacle scenarios |
| Local automated tests | 260 passed, 2 optional PyBullet tests skipped |
| Acceptance | `AMR4WD_ACCEPTANCE_PASS` on 2026-07-17; evidence copied under `artifacts/remote_final/` |
| Real hardware | Not validated; follow `hardware/README.md` before making sim-to-real claims |

## Robot and task contract

| Item | Definition |
|---|---|
| Robot | `assets/amr4wd_research_platform.urdf/.usd` |
| Gym task | `Isaac-AMR4WD-Navigation-Direct-v0` |
| Wheels | front-left, front-right, rear-left, rear-right |
| Observation | goal distance, sin/cos bearing, forward/yaw velocity, eight normalized obstacle ranges |
| Action | normalized continuous `[linear_velocity, angular_velocity]` (`amr4wd_body_twist_v1`) |
| Wheel mapping | `left=(v-omega*L/2)/r`; `right=(v+omega*L/2)/r`; duplicated front/rear |
| Success | goal radius reached |
| Failures | obstacle collision, arena exit/fall, or timeout |
| Curriculum | open field, then one through six randomized obstacles |

Rewards encourage goal progress, success, aligned forward motion, smooth actions, and efficient commands. Penalties cover collision, timeout, arena exit, moving away, excessive steering, oscillation, and remaining stationary.

## Run on the remote Isaac machine

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1

# Seeded random-policy runtime and finite-value smoke
D:\IsaacLab\isaaclab.bat -p scripts\isaac_lab_smoke.py `
  --headless --num_envs 16 --steps 240 --action_mode random --seed 20260716

# PPO training
D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py `
  --headless --num_envs 32 --max_iterations 1600 --seed 20260716

# Twenty stress/obstacle layouts plus 100 unseen nominal layouts
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --checkpoint models\isaac_lab\best_model.pt --episodes 20 --nominal_episodes 100 `
  --seed_base 99000 `
  --max_retries_per_test 3 --min_nominal_success_rate 0.90 `
  --artifacts_dir artifacts\evaluation `
  --output artifacts\evaluation\detailed_episodes.json

# Plot reference and executed paths
D:\IsaacLab\_isaac_sim\python.bat scripts\plot_isaac_lab_evaluation.py `
  --report artifacts\evaluation\detailed_episodes.json `
  --output artifacts\evaluation\trajectories.png

# GUI playback (run inside the remote Windows desktop session)
D:\IsaacLab\isaaclab.bat -p scripts\view_isaac_lab_goal.py `
  --checkpoint models\isaac_lab\best_model.pt --episode_seed 91000 --real_time
```

## Repository map

```text
assets/                 canonical AMR4WD URDF/USD and layered USD configuration
src/isaac_lab/          randomized DirectRLEnv, geometry, PPO and deployment contract
src/ros2/               policy and independent safety nodes
scripts/                Isaac train, evaluate, plot, export, view and verification tools
tests/                  local contract and unit tests
reports/                runtime evidence and evaluation output
hardware/               calibration data template and physical acceptance gate
Chapters/ Notebooks/    educational RL material
PDFs/                   printable course chapters
```

## Core files

- `src/isaac_lab/direct_goal_env.py` — AMR4WD randomized navigation environment.
- `src/isaac_lab/navigation_geometry.py` — batched obstacle collision and eight-range model.
- `src/isaac_lab/rsl_rl_goal_cfg.py` — PPO configuration.
- `src/isaac_lab/deployment_contract.py` — exact 13-input/four-wheel inference interface.
- `scripts/evaluate_isaac_lab_goal.py` — unseen-layout metrics and trajectory capture.
- `scripts/plot_isaac_lab_evaluation.py` — obstacles, obstacle-aware A* reference, executed path, goal, collision.
- `scripts/run_amr4wd_acceptance.cmd` — rendered 1/4, headless 16, forced retry, evaluation and hash-consistency gate.
- `scripts/build_remote_handoff.py` — network-free, source-only ZIP with SHA-256 manifest.
- `src/ros2/policy_node.py` — odometry, goal, and `/scan` policy input.
- `src/ros2/safety_node.py` — clipping, e-stop, and stale-command watchdog.

## Local checks

```powershell
cd 'C:\Users\Lenovo\Desktop\Reinforcement Learning Project'
.\RLenv\Scripts\python.exe scripts\verify_isaac_task_registration.py
.\RLenv\Scripts\python.exe -m pytest -q
```

See `GUIDE.md` for remote operation, TensorBoard, artifact transfer, and cleanup. See
`reports/AMR4WD_READINESS.md` for the exact completion gate. Simulation training,
evaluation, rendering, video recording, export, and acceptance are complete.
Physical-robot validation remains pending.
