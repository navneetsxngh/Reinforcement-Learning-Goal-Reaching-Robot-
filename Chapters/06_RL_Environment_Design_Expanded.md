# Chapter 6 - RL Environment Design

## Learning objective

Observation space, action space, rewards, reset, step, and termination choices.

## Beginner theory

Environment is exam paper for agent. Wrong observation or reward teaches wrong behavior.

### Real-world analogy

Teacher grading analogy: grade desired outcome, not easy-to-cheat proxy.

## Mathematical view

Reward can be progress + goal bonus - collision penalty - time penalty. Keep each term in reward points and inspect scale.

## Differential-drive robot connection

Robot observation later contains relative goal, heading error, and obstacle information; action becomes bounded velocity command.

## Practical notebook

Notebook: `../Notebooks/06_RL_Environment_Design.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
previous_distance, current_distance = 4.0, 3.7
reached_goal, collision = False, False
progress = previous_distance - current_distance
reward = progress - 0.01
if reached_goal: reward += 10.0
if collision: reward -= 5.0
print('Progress reward:', progress)
print('Total reward:', reward)
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Build reward from components; test goal/collision/time-limit branches; explain why reset must randomize valid starts.

## Common mistakes

Rewarding spin; leaking hidden state; ending episode without reset.

## Summary

RL Environment Design is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
