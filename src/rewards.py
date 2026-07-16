"""Reward calculation for the goal-reaching task.

Pure function: the environment decides reached/collided flags and passes them in.
The reward function never sets termination itself, so the agent cannot trick it
into granting the goal bonus without actually reaching the goal.

Reward hacking notes (see docstring of compute_reward):
- progress term is bounded by real displacement, so oscillation nets ~0 over a cycle;
- goal_bonus fires only when the env reports reached=True (distance < threshold);
- collision_penalty fires only when the env reports collided=True (wall hit).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import RewardConfig


def _as_action(action: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate and convert action to a 1-D float array."""
    arr = np.asarray(action, dtype=float).ravel()
    if arr.size != 2:
        raise ValueError(f"action must have 2 elements [v, omega], got {arr.size}")
    return arr


def compute_reward(
    prev_distance: float,
    new_distance: float,
    reached: bool,
    collided: bool,
    action: Sequence[float] | np.ndarray,
    prev_action: Sequence[float] | np.ndarray | None,
    config: RewardConfig,
) -> tuple[float, dict[str, float]]:
    """Compute the step reward and a breakdown of each term.

    Inputs:
        prev_distance: distance to goal before this step (meters).
        new_distance: distance to goal after this step (meters).
        reached: True if the env detected goal reach this step.
        collided: True if the env detected a collision this step.
        action: commanded [linear_velocity, angular_velocity] after clipping.
        prev_action: previous step's action, or None on the first step.
        config: RewardConfig with term weights.

    Output: (total_reward, terms_dict) where terms_dict names each contribution
    so you can log and debug reward shaping.

    Terms:
        progress    = progress_gain * (prev_distance - new_distance)
        goal        = goal_bonus if reached else 0
        step        = step_penalty  (every step)
        collision   = collision_penalty if collided else 0
        jerk        = -jerk_penalty * ||action - prev_action||  (0 if jerk_penalty=0)
        action_cost = -action_penalty * ||action||              (0 if action_penalty=0)

    Reward hacking: progress is bounded by physical displacement, so back-and-forth
    motion cancels out. The goal bonus cannot fire without reached=True, which the
    env gates on the true distance threshold. A collision always pays the large
    negative penalty regardless of progress, discouraging wall-hugging.
    """
    if prev_distance < 0 or new_distance < 0:
        raise ValueError("distances must be non-negative")

    action_arr = _as_action(action)
    prev_arr = _as_action(prev_action) if prev_action is not None else action_arr

    progress = config.progress_gain * (prev_distance - new_distance)
    goal_term = config.goal_bonus if reached else 0.0
    step_term = config.step_penalty
    collision_term = config.collision_penalty if collided else 0.0

    jerk_term = 0.0
    if config.jerk_penalty > 0:
        jerk_term = -config.jerk_penalty * float(np.linalg.norm(action_arr - prev_arr))

    action_term = 0.0
    if config.action_penalty > 0:
        action_term = -config.action_penalty * float(np.linalg.norm(action_arr))

    total = progress + goal_term + step_term + collision_term + jerk_term + action_term

    terms = {
        "progress": float(progress),
        "goal": float(goal_term),
        "step": float(step_term),
        "collision": float(collision_term),
        "jerk": float(jerk_term),
        "action_cost": float(action_term),
        "total": float(total),
    }
    return float(total), terms