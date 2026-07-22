# AMR4WD Isaac Lab task

This package supports one robot and one production task.

- Robot: `assets/amr4wd_research_platform.usd`
- Environment: `AMR4WDNavigationEnv`
- Gym task ID: `Isaac-AMR4WD-Navigation-Direct-v0`
- Observation: 13 values (goal/motion + eight obstacle ranges)
- Action: versioned normalized body twist mapped to bounded four-wheel velocity targets
- Trainer: RSL-RL PPO
- Obstacles: one-to-six managed PhysX cuboids, regenerated on resets
- Randomization: start, goal, layouts, motor strength, lag, observation noise/bias, friction

Files:

- `amr4wd_asset.py` — authoritative paths, dimensions, joints, and sensor frames.
- `direct_goal_env.py` — the executable `DirectRLEnv`.
- `navigation_geometry.py` — batched collision/range calculations.
- `rsl_rl_goal_cfg.py` — PPO settings.
- `deployment_contract.py` — inference inputs and four-wheel outputs.

Importing `src.isaac_lab` registers the task using Isaac Lab 2.3.2 string
entry points. Static metadata can be checked without launching Isaac:

```powershell
python scripts\verify_isaac_task_registration.py
```

This proves registry and source metadata only. Runtime proof still requires
launching through `D:\IsaacLab\isaaclab.bat` and running
`scripts\verify_isaac_lab_direct_task.py`; that gate creates the registered
task through `gym.make`, unwraps it, and then verifies DirectRLEnv/PhysX state.

Run commands from the repository root; see `GUIDE.md`. AMR4WD is the only supported simulation robot.

Record one selected policy episode with the official Isaac Lab 2.3
`RecordVideo` wrapper order:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\record_isaac_lab_policy.py `
  --headless --checkpoint <model_best.pt> --episode_seed 91000
```

Recording uses one Gym environment with `render_mode="rgb_array"` and cameras
enabled at AppLauncher creation. It writes PASS evidence only after encoder
close and MP4 size/header verification. Existing optional viewport-screenshot
verification remains separate.
