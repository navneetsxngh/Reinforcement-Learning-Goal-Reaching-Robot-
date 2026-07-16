# Chapter 10 - Training

## Learning objective

Stable-Baselines3 training, callbacks, checkpoints, evaluation, TensorBoard, logs, and GPU considerations.

## Beginner theory

Training repeats experience collection and policy updates. Checkpoints protect good model from later bad update.

### Real-world analogy

Student practice-test analogy: training score is not final exam on unseen starts.

## Mathematical view

Mean reward is average episode score; success rate is successful episodes divided by total episodes. Both matter.

## Differential-drive robot connection

Robot policy trains in simulation, then evaluates on held-out goal positions.

## Practical notebook

Notebook: `../Notebooks/10_Training.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
import matplotlib.pyplot as plt
episodes = np.arange(1, 51)
mean_reward = -20 + 0.8*episodes + np.random.default_rng(7).normal(0, 3, len(episodes))
plt.plot(episodes, mean_reward); plt.xlabel('Episode'); plt.ylabel('Mean reward'); plt.grid(); plt.show()
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Log fake learning curve; save checkpoint naming scheme; explain separate train/evaluation environments.

## Common mistakes

Evaluating training cases only; losing model after crash; ignoring seeds.

## Summary

Training is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
