# Chapter 4 - Mobile Robot Kinematics

## Learning objective

Coordinate frames, pose, wheel speed, forward and inverse kinematics, and odometry.

## Beginner theory

A differential-drive robot has left and right wheels. Equal wheel speeds drive straight; unequal speeds curve. Pose is (x, y, heading).

### Real-world analogy

Shopping cart analogy: push both sides equally to go straight; push one side more to curve.

## Mathematical view

v = r(w_right + w_left)/2 and omega = r(w_right - w_left)/L. Here r is wheel radius in meters; L is wheel separation in meters; v uses m/s; omega uses rad/s.

## Differential-drive robot connection

Robot controller converts desired linear/angular velocity into wheel angular speeds.

## Practical notebook

Notebook: `../Notebooks/04_Mobile_Robot_Kinematics.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
import matplotlib.pyplot as plt
r, L, dt = 0.05, 0.30, 0.05
w_left, w_right = 4.0, 6.0
v = r * (w_right + w_left) / 2
omega = r * (w_right - w_left) / L
x, y, theta = 0.0, 0.0, 0.0
path = []
for _ in range(100):
    x += dt * v * np.cos(theta)
    y += dt * v * np.sin(theta)
    theta += dt * omega
    path.append((x, y))
path = np.array(path)
plt.plot(path[:, 0], path[:, 1]); plt.axis('equal'); plt.grid(); plt.show()
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Compute one forward-kinematics example; plot circular path; explain radians versus degrees.

## Common mistakes

Mixing degrees and radians; swapping left/right wheel signs; forgetting units.

## Summary

Mobile Robot Kinematics is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
