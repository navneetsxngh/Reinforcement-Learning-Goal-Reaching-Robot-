"""Policy evaluation: success rate, reward, length, path efficiency, collisions.

Works with a Stable-Baselines3 model (has .predict) or any callable
policy(obs) -> action. Saves results as JSON and CSV using stdlib only.
No model is evaluated in this file by default; the user calls evaluate_policy later.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .geometry import distance


def _predict_action(policy: Any, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
    """Get an action from either an SB3 model or a callable policy.

    SB3 models have .predict(obs, deterministic=...) returning (action, state).
    A plain callable is invoked as policy(obs) and should return an action array.
    """
    if hasattr(policy, "predict"):
        action, _ = policy.predict(np.asarray(obs), deterministic=deterministic)
        return np.asarray(action, dtype=np.float64).ravel()
    if callable(policy):
        return np.asarray(policy(np.asarray(obs)), dtype=np.float64).ravel()
    raise TypeError("policy must be an SB3 model (has .predict) or a callable")


def evaluate_policy(
    policy: Any,
    env: Any,
    n_episodes: int = 20,
    seed: int | None = None,
    deterministic: bool = True,
) -> dict[str, float]:
    """Run n_episodes episodes and compute aggregate metrics.

    Inputs:
        policy: SB3 model or callable(obs)->action.
        env: Gymnasium env with reset/step returning the standard 5-tuple.
        n_episodes: number of evaluation episodes.
        seed: optional base seed; each episode uses seed + i for reproducibility.
        deterministic: passed to SB3 .predict (greedy actions).

    Output: dict with success_rate, mean_reward, mean_episode_length,
        path_efficiency, collision_rate. Each is a float.
    """
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")

    successes = 0
    collisions = 0
    total_reward = 0.0
    total_length = 0
    total_efficiency = 0.0
    valid_efficiency = 0  # episodes where path_length > 0

    for i in range(n_episodes):
        ep_seed = None if seed is None else seed + i
        obs, info = env.reset(seed=ep_seed)
        start = np.asarray(info.get("start", np.zeros(2)), dtype=float)[:2]
        goal = np.asarray(info.get("goal", np.zeros(2)), dtype=float)[:2]
        straight = distance(start, goal)

        ep_reward = 0.0
        ep_length = 0
        path_length = 0.0
        prev_pos = start.copy()
        ep_success = False
        ep_collision = False
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = _predict_action(policy, obs, deterministic)
            obs, reward, terminated, truncated, step_info = env.step(action)
            ep_reward += float(reward)
            ep_length += 1
            # Path length = sum of step displacements (env stores current pos in info?).
            # We reconstruct position from obs is unreliable; use env internal state if exposed.
            cur_pos = np.asarray(getattr(env, "_state", np.zeros(3)), dtype=float)[:2]
            path_length += distance(prev_pos, cur_pos)
            prev_pos = cur_pos.copy()
            if step_info.get("reached", False):
                ep_success = True
            if step_info.get("collided", False):
                ep_collision = True

        successes += int(ep_success)
        collisions += int(ep_collision)
        total_reward += ep_reward
        total_length += ep_length
        if path_length > 1e-9:
            total_efficiency += straight / path_length
            valid_efficiency += 1

    n = float(n_episodes)
    return {
        "success_rate": successes / n,
        "mean_reward": total_reward / n,
        "mean_episode_length": total_length / n,
        "path_efficiency": (total_efficiency / valid_efficiency) if valid_efficiency else 0.0,
        "collision_rate": collisions / n,
        "n_episodes": n,
    }


def save_json(metrics: dict[str, float], path: str | Path) -> None:
    """Write metrics dict to a JSON file (pretty-printed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


def save_csv(metrics: dict[str, float], path: str | Path) -> None:
    """Write a single-row CSV: header = metric names, row = values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(metrics.keys())
        writer.writerow(metrics.values())