# Compatibility report

Verified 2026-07-17.

| Component | Local Lenovo PC | Remote Isaac PC |
|---|---|---|
| OS | Windows 11 | Windows 11 |
| GPU | RTX 3050 Laptop, 6 GB | RTX 5070 Ti Laptop, 12 GB |
| NVIDIA driver | 610.74 | 591.74 |
| Python/PyTorch | `RLenv`, CPU-only PyTorch | Isaac-bundled Python/PyTorch, CUDA available |
| Isaac Sim | Not production runtime | 5.1 |
| Isaac Lab | Not installed in `RLenv` | 2.3.2 at `D:\IsaacLab` |
| RL framework | SB3 educational path | RSL-RL 5.0.1 production PPO |

Production stack stays pinned to Isaac Sim 5.1 plus Isaac Lab 2.3.2. Root
`requirements.txt` must not replace Isaac Sim, Isaac Lab, RSL-RL, CUDA, or
Isaac-bundled PyTorch.

Remote 12 GB VRAM is below NVIDIA's 16 GB basic recommendation, therefore
constrained. Measured workload still passed:

- 1 and 4 environments rendered;
- 16 environments headless verification;
- 32 environments PPO training;
- 2,457,600 environment steps without allocation failure.

Local CPU-only environment is for source tests, notebooks, plots, and artifact
inspection—not proof of Isaac CUDA behavior. PyBullet is optional.

Official version sources are recorded in `docs/isaac_stack.md`.
