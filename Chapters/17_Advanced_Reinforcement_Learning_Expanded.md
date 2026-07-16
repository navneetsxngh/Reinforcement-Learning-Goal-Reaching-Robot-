# Chapter 17 - Advanced Reinforcement Learning

## Learning objective

Curriculum learning, residual RL, model-based RL, offline RL, hierarchical RL, and imitation learning.

## Beginner theory

Advanced methods add tools after baseline is understood and measured.

### Real-world analogy

School analogy: addition before algebra; experienced driver plus small corrective helper.

## Mathematical view

Curriculum changes task difficulty over stages. Residual action is a_learned plus a_safe_controller. Offline RL learns from fixed logged transitions.

## Differential-drive robot connection

Curriculum can start robot near goal, then increase distance/noise; residual policy can correct safe classical controller.

## Practical notebook

Notebook: `../Notebooks/17_Advanced_Reinforcement_Learning.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
curriculum = [
    {'stage': 1, 'goal_distance_m': 1.0, 'sensor_noise': 0.0},
    {'stage': 2, 'goal_distance_m': 3.0, 'sensor_noise': 0.02},
    {'stage': 3, 'goal_distance_m': 5.0, 'sensor_noise': 0.05},
]
for stage in curriculum: print(stage)
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Make curriculum schedule; compare baseline and advanced method under same evaluation budget.

## Common mistakes

Adding complexity before baseline works; comparing different budgets; forgetting safety controller limits.

## Summary

Advanced Reinforcement Learning is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
