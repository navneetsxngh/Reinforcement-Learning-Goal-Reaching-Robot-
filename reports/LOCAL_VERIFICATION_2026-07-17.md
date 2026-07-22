# Verification summary — 2026-07-17

## Local Lenovo regression

```text
260 passed, 2 skipped in 12.12 s
```

Both skips are optional PyBullet integration tests. Isaac Lab PPO does not use
PyBullet.

## Remote Isaac proof

- Isaac Sim 5.1, Isaac Lab 2.3.2, RSL-RL 5.0.1.
- Current manual motion report passed every required movement and limit check.
- Official Gym task created through `gym.make`.
- 1/4 rendered and 16 headless environment verification passed.
- Full PPO and final held-out evaluation completed.
- Final acceptance artifact reports `acceptance_passed: true`.

## Contract

Policy contract is `amr4wd_body_twist_v1`: 13 observations, normalized body
`[v, omega]` output at 20 Hz, bounded conversion to four wheel velocity targets.
Evaluation, export, ROS 2, and acceptance reject missing or mismatched metadata.

Canonical checkpoint SHA-256:
`9d5eba13a3474d781abf859ea10a300098a7a475d045f8fe55c34732126e6330`.
