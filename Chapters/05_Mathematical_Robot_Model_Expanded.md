# Chapter 5 - Mathematical Robot Model

## Learning objective

State vectors, control inputs, assumptions, nonlinear state equations, and numerical integration.

## Beginner theory

Model predicts small motion step from current pose and commanded velocity. It is a simplified digital twin, not full physics.

### Real-world analogy

Map app estimates next location from speed and direction; repeating tiny steps draws route.

## Mathematical view

x_next = x + dt*v*cos(theta); y_next = y + dt*v*sin(theta); theta_next = theta + dt*omega. dt uses seconds.

## Differential-drive robot connection

Model becomes core simulator inside later RL environment.

## Practical notebook

Notebook: `../Notebooks/05_Mathematical_Robot_Model.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
import matplotlib.pyplot as plt
dt, v, omega = 0.05, 0.4, 0.5
state = np.array([0.0, 0.0, 0.0])
history = []
for _ in range(120):
    x, y, theta = state
    state = np.array([x + dt*v*np.cos(theta), y + dt*v*np.sin(theta), theta + dt*omega])
    history.append(state.copy())
history = np.array(history)
plt.plot(history[:, 0], history[:, 1]); plt.axis('equal'); plt.grid(); plt.show()
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Change dt; compare straight and turning motion; observe integration error.

## Common mistakes

Using dt too large; assuming no slip is always true; calling kinematics dynamics.

## Summary

Mathematical Robot Model is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
