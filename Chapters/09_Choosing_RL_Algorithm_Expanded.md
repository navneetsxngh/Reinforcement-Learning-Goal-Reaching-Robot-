# Chapter 9 - Choosing RL Algorithm

## Learning objective

DQN, A2C, PPO, action types, stability, sample efficiency, and compute tradeoffs.

## Beginner theory

Algorithm choice depends first on action space. Fixed button choices fit DQN; continuous velocity commands fit PPO naturally.

### Real-world analogy

Driving controls analogy: buttons versus smooth steering wheel.

## Mathematical view

DQN selects argmax Q(s,a). PPO changes policy gradually with clipped updates. A2C combines actor policy and critic value estimate.

## Differential-drive robot connection

Use DQN for early discrete GridWorld; use PPO for final continuous linear/angular velocity control.

## Practical notebook

Notebook: `../Notebooks/09_Choosing_RL_Algorithm.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
algorithms = {'DQN': {'discrete': True, 'continuous': False}, 'A2C': {'discrete': True, 'continuous': True}, 'PPO': {'discrete': True, 'continuous': True}}
action_type = 'continuous'
for name, support in algorithms.items():
    print(name, 'fits' if support[action_type] else 'does not fit', action_type, 'actions')
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Make comparison table; choose algorithm from discrete or continuous action flag.

## Common mistakes

Claiming one algorithm always wins; comparing algorithms with different rewards or evaluation starts.

## Summary

Choosing RL Algorithm is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
