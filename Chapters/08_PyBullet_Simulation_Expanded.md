# Chapter 8 - PyBullet Simulation

## Learning objective

URDF, rigid bodies, joints, motors, collision, friction, gravity, time step, and debugging.

## Beginner theory

PyBullet is safe virtual test room where robot can collide, slip, and move under motor limits.

### Real-world analogy

Video game world that must obey mass and contact, not only look realistic.

## Mathematical view

Physics advances in time steps: state_next is result of forces, contacts, constraints, and dt. Smaller dt can improve numerical accuracy but costs compute.

## Differential-drive robot connection

Robot URDF describes links/wheels; wheel motor commands are tested before RL hides physics errors.

## Practical notebook

Notebook: `../Notebooks/08_PyBullet_Simulation.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
from importlib.util import find_spec
print('PyBullet installed:', find_spec('pybullet') is not None)
gravity, friction, time_step = 9.81, 0.8, 1/240
print({'gravity_m_per_s2': gravity, 'friction': friction, 'time_step_s': time_step})
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Check package; create simple physics parameter table; later load a URDF and validate joint directions.

## Common mistakes

Using visual mesh as collision mesh; wrong wheel axis; unrealistic friction.

## Summary

PyBullet Simulation is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
