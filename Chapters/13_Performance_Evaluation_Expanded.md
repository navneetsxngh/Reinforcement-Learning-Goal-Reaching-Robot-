# Chapter 13 - Performance Evaluation

## Learning objective

Reward, success rate, path efficiency, generalization, robustness, ablations, and failure analysis.

## Beginner theory

Evaluation asks whether learned behavior works on new starts and disturbances, not only whether training graph rises.

### Real-world analogy

Road-test analogy: one smooth parking-lot drive does not prove safe city driving.

## Mathematical view

Success rate = successes/episodes. Path efficiency = straight_line_distance/actual_path_length; near 1 means direct path.

## Differential-drive robot connection

Robot evaluates unseen goals, changed friction, and sensor noise.

## Practical notebook

Notebook: `../Notebooks/13_Performance_Evaluation.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
successes, episodes = 18, 20
straight_distance, path_length = 5.0, 6.25
success_rate = successes / episodes
path_efficiency = straight_distance / path_length
print('Success rate:', success_rate)
print('Path efficiency:', path_efficiency)
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Compute success rate/path efficiency; plot paths; save failure conditions.

## Common mistakes

Reporting best run only; calling timeout success; ignoring rare dangerous failures.

## Summary

Performance Evaluation is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
