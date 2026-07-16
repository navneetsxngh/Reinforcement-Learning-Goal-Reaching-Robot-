# Chapter 11 - Reward Engineering

## Learning objective

Sparse and dense rewards, shaping, scaling, reward hacking, and navigation reward design.

## Beginner theory

Reward is grading rule. Agent follows numbers literally, not hidden human intention.

### Real-world analogy

Student can game bad grading system; robot can circle target instead of finishing.

## Mathematical view

Potential shaping term is gamma*Phi(next_state)-Phi(state). Progress often uses previous_distance-current_distance.

## Differential-drive robot connection

Navigation reward combines progress, goal bonus, collision penalty, time cost, smooth-action cost.

## Practical notebook

Notebook: `../Notebooks/11_Reward_Engineering.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
previous_distance, current_distance = 3.0, 2.6
progress = previous_distance - current_distance
reward = progress - 0.01 - 0.05
print({'progress': progress, 'time_cost': -0.01, 'smoothness_cost': -0.05, 'total_reward': reward})
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Calculate reward components; change one scale; inspect behavior risk.

## Common mistakes

Huge shaping term; collision penalty that stops all exploration; rewarding only heading.

## Summary

Reward Engineering is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
