# Reinforcement Learning Goal-Reaching Robot

<p align="center">
  <img src="assets/chapter01/01_cover_robot_navigation.png" alt="Differential-drive robot navigating toward a goal" width="420" />
</p>

<p align="center">
  Beginner-friendly robotics project: teach a two-wheel robot to reach random 2D goals using Reinforcement Learning (RL).
</p>

## What this project does

This project builds an autonomous **differential-drive robot**. A differential-drive robot has one powered wheel on each side. By changing left and right wheel speeds, it can drive straight, curve, or turn in place.

The final robot should start from a random position, receive a target location, and learn to reach that target safely. It learns from rewards instead of using a hand-written navigation rule.

```text
Observation -> RL policy -> Velocity action -> Robot environment -> Reward + next observation
```

## Project status

This is an educational project under active development.

| Area | Status |
|---|---|
| Theory chapters, PDFs, and notebooks | Complete for Chapters 1-17 |
| Core Gymnasium environment and support modules | Written and prepared |
| Shared observation module (`src/observations.py`) | Written, keeps all envs in sync |
| Unit tests | 139 passed, 2 optional PyBullet tests skipped on Windows |
| Gymnasium PPO training | Completed; model and evaluation reports saved |
| Isaac Lab PPO training | Completed: 614,400 physical Isaac Lab transitions with RSL-RL |
| Saved models and training logs | Present under `models/`, `logs/`, and `reports/` |
| Full PyBullet robot physics | Implemented: `assets/robot.urdf` + `src/pybullet_environment.py` |
| Command-line scripts (`scripts/`) | Written: train, evaluate, direct-task verification, SB3 and RSL-RL export |
| ROS 2 policy and safety nodes | Implemented with lazy imports and watchdog fix |
| Isaac Lab physical task | Verified `DirectRLEnv`: URDF/USD, PhysX wheels, RSL-RL PPO, nominal and stress held-out episodes |

## Robot task

| RL part | Meaning in this project |
|---|---|
| Agent | PPO policy: robot decision-maker |
| Observation | Goal distance, goal direction, heading error, and robot velocities |
| Gymnasium action | Linear velocity and angular velocity |
| Isaac Lab action | Normalized forward/turn wheel effort; not ROS `cmd_vel` |
| Reward | Progress toward goal, success bonus, time cost, collision penalty |
| Episode | One start-to-goal attempt |
| Success | Robot reaches goal region safely |

Action limits keep motion bounded:

```text
Linear velocity:  -0.5 to +0.5 m/s
Angular velocity: -1.0 to +1.0 rad/s
```

## How learning works

The robot first receives an observation. Its policy chooses a velocity action. The environment moves the robot and returns a reward.

<p align="center">
  <img src="assets/chapter01/02_agent_environment_loop.png" alt="Agent-environment interaction loop" width="520" />
</p>

Typical reward design:

```text
Move closer to goal: positive reward
Reach goal:          +10 reward
Each time step:       -0.01 reward
Collision:            -5 reward
```

## Differential-drive motion

<p align="center">
  <img src="assets/remaining_chapters/chapter04_kinematics.png" alt="Differential-drive robot kinematics illustration" width="460" />
</p>

Equal wheel speeds move robot straight. Different wheel speeds make it turn.

```text
v     = r * (right_wheel_speed + left_wheel_speed) / 2
omega = r * (right_wheel_speed - left_wheel_speed) / wheel_separation
```

`v` is linear velocity. `omega` is angular velocity. `r` is wheel radius.

## Learning path

<p align="center">
  <img src="assets/chapter01/12_learning_progression.png" alt="Progression from GridWorld to real robot" width="560" />
</p>

```text
GridWorld -> NumPy kinematics -> Gymnasium -> PPO training -> PyBullet
-> Domain randomization -> ROS 2 -> Isaac Lab -> Real robot
```

## Project structure

```text
Chapters/     Theory lessons in Markdown
Notebooks/    Beginner practical notebooks
PDFs/         Printable chapter PDFs
src/          Reusable robot and RL code
src/ros2/     ROS 2 policy and safety nodes
src/isaac_lab/ Isaac Lab physical task (remote GPU only)
scripts/      CLI entry points (train, evaluate, run_pybullet, export_policy)
tests/        Unit tests
assets/       Diagrams, figures, plots, and robot.urdf
models/       Future saved RL policies
logs/         Future TensorBoard logs
GUIDE.md      Setup, SSH, remote GPU, and execution instructions
```

## Main code modules

| Module | Purpose |
|---|---|
| [`src/kinematics.py`](src/kinematics.py) | Wheel motion and robot pose integration |
| [`src/geometry.py`](src/geometry.py) | Distance, bearing, and heading-error math |
| [`src/rewards.py`](src/rewards.py) | Navigation reward calculation |
| [`src/safety.py`](src/safety.py) | Action clipping, watchdog, and emergency stop |
| [`src/environment.py`](src/environment.py) | Custom Gymnasium goal-reaching environment |
| [`src/training.py`](src/training.py) | PPO training preparation |
| [`src/evaluation.py`](src/evaluation.py) | Success rate, reward, and path-efficiency metrics |
| [`src/domain_randomization.py`](src/domain_randomization.py) | Noise, delay, slip, and motor mismatch |
| [`src/observations.py`](src/observations.py) | Shared observation builder for all environments |
| [`src/pybullet_environment.py`](src/pybullet_environment.py) | PyBullet physics environment with `assets/robot.urdf` |
| [`src/ros2/`](src/ros2/) | ROS 2 policy and safety nodes (lazy imports) |
| [`src/isaac_lab/`](src/isaac_lab/) | Isaac Lab physical PPO task (remote GPU only) |
| [`scripts/`](scripts/) | CLI entry points: train, evaluate, direct-task verification, policy export |

## Learning materials

| Resource | Description |
|---|---|
| [Chapters](Chapters/) | 17 beginner-friendly theory lessons |
| [Notebooks](Notebooks/) | Runnable examples with Markdown explanations |
| [PDFs](PDFs/) | Printable versions of every chapter |
| [GUIDE.md](GUIDE.md) | Setup, execution, SSH, remote GPU, and Isaac Lab guide |

## Technology stack

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://docs.python.org/3/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/doc/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=python&logoColor=white)](https://matplotlib.org/stable/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?logo=python&logoColor=white)](https://gymnasium.farama.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/docs/stable/)
[![TensorBoard](https://img.shields.io/badge/TensorBoard-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/tensorboard)

- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) - PPO, A2C, and DQN implementations.
- [PyBullet](https://pybullet.org/wordpress/) - Robot physics simulation.
- [ROS 2](https://docs.ros.org/) - Real robot communication and control.
- [NVIDIA Isaac Lab](https://isaac-sim.github.io/IsaacLab/) - GPU-accelerated robot learning and large-scale simulation.

## Safety principles

Safety is separate from learned policy. Even if policy requests unsafe motion, safety layer must clip velocity, stop on emergency signal, and stop when command watchdog expires.

```text
Policy command -> Safety layer -> Robot command
```

## Hardware plan

- Local laptop: notebooks, Gymnasium, and small PyBullet experiments.
- Remote GPU machine: Isaac Sim and Isaac Lab headless training.

Read [GUIDE.md](GUIDE.md) for Windows remote setup, SSH, Isaac Lab commands,
GUI viewing, and file transfer. Read [hardware/README.md](hardware/README.md)
before making any real-hardware sim-to-real claim.

## Start here

1. Read [Chapter 1](Chapters/01_Introduction_to_Reinforcement_Learning_Expanded.md).
2. Open [Notebook 1](Notebooks/01_Introduction_to_Reinforcement_Learning.ipynb).
3. Read [GUIDE.md](GUIDE.md) before running commands.

## License and status

Released under [MIT License](LICENSE). Educational project. Gymnasium and Isaac Lab policies have been trained and evaluated. Isaac Lab results: 18/20 nominal and 20/20 harder held-out simulated-physics episodes. [`reports/isaac_lab_direct_task_verification.json`](reports/isaac_lab_direct_task_verification.json) proves the actual DirectRLEnv/PhysX task. See [`reports/ISAAC_LAB_READINESS.md`](reports/ISAAC_LAB_READINESS.md) for exact evidence, GUI viewing command, export contract, and real-hardware limits. Do not claim hardware-validated sim-to-real deployment until physical robot tests are complete.
