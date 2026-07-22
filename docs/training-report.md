# Isaac Lab PPO training report

Verified 2026-07-17 on Windows 11, Isaac Sim 5.1, Isaac Lab 2.3.2,
RSL-RL 5.0.1, and RTX 5070 Ti Laptop GPU (12 GB).

## Completed run

| Field | Result |
|---|---:|
| Seed | `20260716` |
| Parallel environments | 32 |
| PPO iterations | 1,600 |
| Steps per environment per iteration | 48 |
| Environment steps | 2,457,600 |
| Final measured throughput | 866 FPS |
| Checkpoint interval | 50 iterations |
| Required TensorBoard metrics | All present |

Training ran first to iteration 400, then resumed to absolute iteration 1,600.
Resume preserved checkpoint lineage and metric history. `training_evidence.json`
records checkpoint paths, sizes, hashes, environment steps, metric tags, and
the exact run seed.

The last episodic metric is not a model-selection criterion because it describes
one late training termination. Checkpoints were compared using identical held-out
seeds. Iteration 900 won with 100% nominal success in the selection sweep and
92.86% overall success across its 28 selection scenarios. Later checkpoints
regressed, proving why `model_final.pt` was not selected automatically.

## Selected checkpoint

- Source: `model_900.pt`
- Canonical copy: `models/isaac_lab/best_model.pt`
- SHA-256: `9d5eba13a3474d781abf859ea10a300098a7a475d045f8fe55c34732126e6330`
- Action contract: `amr4wd_body_twist_v1`
- Observation width: 13
- Action width: 2

Final local copies:

- `models/remote_final/isaac_lab/best_model.pt`
- `models/remote_final/isaac_lab/training_evidence.json`
- `logs/isaac_lab_rsl_rl/amr4wd_navigation_isaac_lab/2026-07-17_13-12-56/`

## Reproduce

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1
D:\IsaacLab\isaaclab.bat -p scripts\train_isaac_lab_goal.py `
  --headless --num_envs 32 --max_iterations 1600 --seed 20260716
```

Training in simulator changes network weights. Evaluation retries do not train
or update weights.
