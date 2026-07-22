# Final implementation audit

Audit date: 2026-07-17. Scope: canonical local source plus copied remote Isaac
runtime evidence.

| Requirement | Final status | Evidence |
|---|---|---|
| Only canonical four-wheel AMR | Passed | AMR4WD URDF/USD, four wheel joints, no legacy task registration |
| Manual physics movement | Passed | Forward, reverse, positive/negative arc, rotate, stop, limits, stable pose |
| Registered Isaac task | Passed | `Isaac-AMR4WD-Navigation-Direct-v0` instantiated through `gym.make` |
| Observation/action contract | Passed | Finite `[N,13]` observations and `[N,2]` actions; `amr4wd_body_twist_v1` |
| Parallel worlds | Passed | 1 and 4 rendered; 16 headless |
| Independent reset | Passed | Exact one-of-N restore; zero change in neighboring world state/goal/counter |
| Random starts/goals/obstacles/dynamics | Passed | Runtime environment and 120-case evaluation artifacts |
| NaN/Inf protection | Passed | Runtime probes and evaluation invalid-state rate 0% |
| PPO training | Passed | 1,600 iterations, 32 worlds, 2,457,600 environment steps |
| Periodic/final/best checkpoints | Passed | Hashed training evidence; iteration 900 selected by held-out sweep |
| Required metrics | Passed | Reward, success/failure, time, distance, efficiency, losses, entropy, KL, FPS |
| Same-case bounded retry | Passed | Four exact-fingerprint attempts, cleared state, isolated neighboring worlds |
| Unseen nominal target | Passed | 95/100 first-attempt success; required minimum 90% |
| Evaluation artifacts | Passed | JSON, CSV, plot, screenshots, MP4, failure records |
| Policy export | Passed | TorchScript export; eager/scripted maximum absolute error 0.0 |
| Local regression | Passed | 260 tests passed; 2 optional PyBullet skips |
| Physical robot deployment | Not claimed | Hardware calibration and safety acceptance still required |

Acceptance validator output:
`artifacts/remote_final/verification/acceptance_summary.json` with
`acceptance_passed: true`.

Canonical checkpoint SHA-256:
`9d5eba13a3474d781abf859ea10a300098a7a475d045f8fe55c34732126e6330`.

Repository remains simulation-complete, not real-hardware-complete. Dense obstacle
performance is documented as a limitation rather than hidden.
