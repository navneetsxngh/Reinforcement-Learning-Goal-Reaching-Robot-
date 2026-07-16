# Chapter 15 - Deployment

## Learning objective

Policy inference, ROS 2 nodes, odometry, goal transforms, normalization, velocity commands, safety, emergency stop, and timing.

## Beginner theory

Deployment puts learned decision rule into physical body. Safety layer must override policy.

### Real-world analogy

Seat belt analogy: safety layer remains active even when driver makes mistake.

## Mathematical view

Command clipping: v_safe = clip(v_policy, -v_max, v_max). Control period is dt seconds; inference must finish before next command.

## Differential-drive robot connection

ROS 2 node reads sensors, builds same normalized observation, runs policy, clamps command, publishes motor message.

## Practical notebook

Notebook: `../Notebooks/15_Deployment.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
def safe_command(policy_v, policy_omega, v_max=0.5, omega_max=1.0, emergency_stop=False):
    if emergency_stop: return 0.0, 0.0
    return float(np.clip(policy_v, -v_max, v_max)), float(np.clip(policy_omega, -omega_max, omega_max))
print('Clipped command:', safe_command(0.9, -1.6))
print('Emergency stop:', safe_command(0.2, 0.1, emergency_stop=True))
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Clip unsafe commands; simulate emergency-stop override; measure simple control-loop timing.

## Common mistakes

Using different normalization from training; no watchdog; allowing learned policy to bypass safety.

## Summary

Deployment is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
