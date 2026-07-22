# Final Isaac Lab evaluation report

Verified 2026-07-17 with deterministic `best_model.pt` and unseen seed base
`99000`. Checkpoint SHA-256:
`9d5eba13a3474d781abf859ea10a300098a7a475d045f8fe55c34732126e6330`.

## Results

| Metric | Result |
|---|---:|
| Scenarios | 120 |
| Attempts including retries | 168 |
| Unseen nominal scenarios | 100 |
| Nominal first-attempt success | **95.00%** |
| All-scenario first-attempt success | 86.67% |
| Persistent failure | 13.33% |
| Collision rate | 5.83% |
| Timeout/insufficient-progress rate | 6.67% |
| Boundary failure rate | 0.83% |
| Invalid-state rate | 0.00% |
| Mean time to goal, successes | 10.418 s |
| Mean final distance | 0.547 m |
| Mean reward | 40.190 |
| Mean path length | 5.236 m |
| Mean path efficiency | 0.648 |

Nominal acceptance threshold was 90%; measured result was 95%. Obstacle-heavy
cases remain materially harder. Results do not claim universal obstacle avoidance.
Three of 12 obstacle-category first attempts succeeded in this fixed set; other
cases ended in collision, timeout, insufficient progress, or one boundary exit.

Evaluation also stores obstacle geometry, start/goal, executed trajectory,
obstacle-aware A* reference trajectory, collision point, per-attempt reward,
duration, path length, and failure reason.

## Artifacts

- `artifacts/remote_final/evaluation/detailed_episodes.json`
- `artifacts/remote_final/evaluation/summary.json`
- `artifacts/remote_final/evaluation/attempts.csv`
- `artifacts/remote_final/evaluation/scenario_metrics.csv`
- `artifacts/remote_final/evaluation/failures.csv`
- `artifacts/remote_final/evaluation/trajectories.png`
- `artifacts/remote_final/evaluation/rendered_1_env.png`
- `artifacts/remote_final/evaluation/rendered_4_envs.png`
- `artifacts/remote_final/evaluation/videos/best_policy/`
- `artifacts/evaluation/successful_nominal_video.json`
- `artifacts/evaluation/videos/successful_nominal/` (seed 99020; reached goal in 74 steps)

## Reproduce

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\evaluate_isaac_lab_goal.py `
  --headless --checkpoint models\isaac_lab\best_model.pt `
  --episodes 20 --nominal_episodes 100 --seed_base 99000 `
  --max_retries_per_test 3 --min_nominal_success_rate 0.90 `
  --artifacts_dir artifacts\evaluation `
  --output artifacts\evaluation\detailed_episodes.json
```
