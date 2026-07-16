# Chapter 7 - Gymnasium Environment

## Learning objective

Gymnasium API, spaces, reset, step, rendering, and environment testing.

## Beginner theory

Gymnasium is common contract between environment and RL algorithm. reset starts episode; step advances one transition.

### Real-world analogy

Restaurant order format analogy: kitchen and waiter must agree on exact fields.

## Mathematical view

reset returns observation, info. step returns observation, reward, terminated, truncated, info. done is terminated or truncated.

## Differential-drive robot connection

Custom goal-reaching robot class will implement this interface before Stable-Baselines3 training.

## Practical notebook

Notebook: `../Notebooks/07_Gymnasium_Environment.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
class TinyEnv:
    def __init__(self): self.position = 0
    def reset(self):
        self.position = 0
        return self.position, {}
    def step(self, action):
        self.position = max(0, min(4, self.position + action))
        terminated = self.position == 4
        return self.position, 10.0 if terminated else -0.1, terminated, False, {}
env = TinyEnv()
print(env.reset())
print(env.step(1))
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Implement tiny compatible class; print one transition; check output shape and flags.

## Common mistakes

Returning wrong shape; confusing terminated with truncated; updating state after returning observation.

## Summary

Gymnasium Environment is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
