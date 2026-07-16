# Chapter 12 - Hyperparameter Tuning

## Learning objective

Learning rate, gamma, GAE lambda, clipping, entropy, batch size, epochs, networks, and controlled experiments.

## Beginner theory

Hyperparameters are training settings, not learned answers. Change them carefully and compare fair experiments.

### Real-world analogy

Pen pressure analogy: too strong ruins page; too weak changes nothing.

## Mathematical view

Learning rate controls update size; entropy coefficient encourages exploration; gamma controls planning horizon.

## Differential-drive robot connection

Tune policy for robot using multiple seeds and fixed evaluation scenarios.

## Practical notebook

Notebook: `../Notebooks/12_Hyperparameter_Tuning.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
learning_rates = [0.0001, 0.0003, 0.001]
results = {rate: 60 + 10*np.log10(rate/0.0001 + 1) for rate in learning_rates}
for rate, score in results.items(): print(rate, round(score, 1))
print('Keep seed, environment, and evaluation tests fixed when comparing.')
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Build small parameter grid; plot mean results; record seed, reward design, and budget.

## Common mistakes

Changing many settings at once; choosing one lucky seed; tuning on test scenarios.

## Summary

Hyperparameter Tuning is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
