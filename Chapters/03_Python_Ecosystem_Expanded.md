# Chapter 3 - Python Ecosystem

## Beginner guide to tools used in reinforcement-learning robotics

**Prerequisites:** Chapters 1 and 2. **Study time:** 3-4 hours.

## Learning objective

Understand tool roles before using them: Python, virtual environments, NumPy, Matplotlib, Gymnasium, Stable-Baselines3, PyTorch, TensorBoard, and PyBullet.

## 1. Python and virtual environments

Python is language connecting every part of this project. A virtual environment is separate package box for one project. Jupyter kernel must use same Python inside that box. If terminal installs package but notebook cannot import it, kernel and installation Python usually differ. Print sys.executable first when debugging.

## 2. NumPy

NumPy stores many numeric values efficiently. A robot observation can be float32 vector: position, heading, speed, goal distance. Shape (5,) means one vector with five values. Shape (32, 5) means batch of 32 observations. Shape mistakes are common: algorithm may expect batch but receive one observation.

## 3. Matplotlib

Matplotlib turns numbers into plots. It can show robot path, reward per episode, success rate, value estimates, and sensor signals. Plot is debugging tool, not proof policy works. Always label axes and units. Use equal axes for 2D map so one meter looks equal horizontally and vertically.

## 4. Gymnasium

Gymnasium provides common environment contract. reset returns initial observation and info. step accepts action and returns next observation, reward, terminated, truncated, info. This standard lets one algorithm work with many environments. Our Chapter 7 robot environment will follow this contract.

## 5. Stable-Baselines3

Stable-Baselines3 supplies tested implementations of DQN, A2C, PPO, callbacks, logging, and evaluation. It does not design your task for you. Environment observation, action, rewards, and termination still decide what agent can learn. We use it later after custom environment is checked.

## 6. PyTorch

PyTorch builds neural networks from tensors. Tensor is numeric array with added support for GPU computation and automatic gradients. Policy network receives observation tensor and produces action or action-distribution parameters. Critic estimates value. Chapter 3 only introduces purpose; neural-network training comes later.

## 7. TensorBoard

TensorBoard reads saved training logs. It helps compare reward curves, episode length, losses, entropy, and success rate. A rising reward curve can hide collisions, so later evaluation will use several metrics and stored trajectories.

## 8. PyBullet

PyBullet is physics simulator. It loads robot URDF models, applies gravity, simulates joints, contacts, friction, motors, and collision. It is a bridge between simple NumPy motion and more realistic robot behavior. Policy can learn wrong behavior if simulated friction or actuator limits are unrealistic.

## 9. Toolkit flow

Python runs code. NumPy stores data. Matplotlib shows data. Gymnasium defines environment. Stable-Baselines3 trains agent. PyTorch runs neural networks. TensorBoard observes training. PyBullet simulates physical robot. Isaac Lab comes later when GPU-parallel, high-fidelity robot learning is useful.

## 10. Common mistakes

Do not install packages into one Python then run another Jupyter kernel. Do not ignore array shape/dtype. Do not trust one pretty plot. Do not train before environment reset and step are tested. Do not install every robotics simulator on first day; add tool when chapter needs it.

## Exercises

Beginner: print sys.executable; make vector of five float32 values; plot straight path. Intermediate: make batch of ten observations; plot random reward curve; explain shape. Challenge: make trajectory with noise and explain which plot features may indicate sensor noise.

## Summary

This chapter built tool map and practical habits. Next chapter uses NumPy and Matplotlib again to derive differential-drive robot kinematics.

## Notebook practice

Run `../Notebooks/03_Python_Ecosystem.ipynb`. Every code cell has a Markdown explanation before it. Code checks interpreter, builds observation vectors/batches, plots a trajectory, and checks optional future-course packages.

## Requirements

`requirements.txt` now lists current notebook tools plus future packages: gymnasium, stable-baselines3, torch, tensorboard, pybullet. Install only when ready: `python -m pip install -r requirements.txt`.

## References

- NumPy Documentation: https://numpy.org/doc/
- Matplotlib Documentation: https://matplotlib.org/stable/
- Gymnasium Environment API: https://gymnasium.farama.org/api/env/
- Stable-Baselines3 Documentation: https://stable-baselines3.readthedocs.io/
- PyTorch Documentation: https://pytorch.org/docs/stable/
- PyBullet Quickstart Guide: https://pybullet.org/wordpress/
