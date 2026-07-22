# AMR4WD readiness gate

## Simulation status: passed

- Canonical AMR4WD URDF/USD: passed.
- Current manual four-wheel physics motion: passed.
- Registered Isaac Sim 5.1 / Isaac Lab 2.3.2 task: passed.
- Rendered 1/4 and headless 16 environment gates: passed.
- PPO training: 1,600 iterations, 32 environments, 2,457,600 steps.
- Best checkpoint: iteration 900, SHA-256
  `9d5eba13a3474d781abf859ea10a300098a7a475d045f8fe55c34732126e6330`.
- Unseen nominal evaluation: 95/100 first-attempt success.
- All 120 evaluation scenarios: 86.67% first-attempt success.
- Policy video and rendered screenshots: produced.
- TorchScript export parity: maximum absolute error 0.0.
- Local tests: 260 passed, 2 optional PyBullet skips.
- Final validator: `AMR4WD_ACCEPTANCE_PASS`.

## Hardware status: not passed

No simulation result proves physical safety. Real motor direction, encoder signs,
geometry, latency, current limits, watchdog, hardware e-stop, and bounded trials
must pass `hardware/README.md` before sim-to-real readiness is claimed.

## Honest limitation

Dense obstacle layouts still fail through collision or timeout. Project is ready
for simulation research and continued PPO improvement, not production autonomous
deployment.
