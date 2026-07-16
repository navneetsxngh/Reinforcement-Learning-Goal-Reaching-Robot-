# Chapter 14 - Domain Randomization

## Learning objective

Sensor noise, encoder/IMU noise, motor mismatch, slip, friction, battery variation, delays, disturbances, and sim-to-real transfer.

## Beginner theory

Train across realistic variations so policy learns robust behavior instead of memorizing one perfect simulator.

### Real-world analogy

Driving practice on dry road only versus dry, wet, and rough roads.

## Mathematical view

Observation_noise = true_observation + random_noise. Motor gain can be sampled around 1.0 each episode.

## Differential-drive robot connection

Randomize plausible wheel radius, friction, noise, delay before moving policy toward physical robot.

## Practical notebook

Notebook: `../Notebooks/14_Domain_Randomization.ipynb`

Run Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.

```python
import numpy as np
rng = np.random.default_rng(7)
true_distance = 3.0
noisy_distances = true_distance + rng.normal(0, 0.05, 10)
motor_gain = rng.uniform(0.9, 1.1)
print('Noisy readings:', noisy_distances.round(3))
print('Episode motor gain:', round(motor_gain, 3))
```

## Why this code exists

It turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.

## Exercises

Add Gaussian sensor noise; sample motor scale; compare nominal and randomized success rate.

## Common mistakes

Randomizing impossible ranges; randomizing evaluation only; ignoring measured hardware bounds.

## Summary

Domain Randomization is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.

## Recommended sources

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.
- Official Gymnasium documentation: https://gymnasium.farama.org/
- Official PyTorch documentation: https://pytorch.org/docs/stable/
