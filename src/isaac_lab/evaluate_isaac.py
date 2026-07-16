"""Evaluate a trained PPO policy on the Isaac Lab goal-reaching task (scaffold).

Run ONLY on a remote GPU machine with Isaac Sim + Isaac Lab installed. Imports
Isaac Lab lazily; on the local laptop this module is for inspection only.

Usage on the remote box:
    python -m src.isaac_lab.evaluate_isaac --checkpoint isaac_models/... --episodes 20

Metrics mirror src.evaluation.evaluate_policy: success_rate, mean_reward,
mean_episode_length, path_efficiency, collision_rate. The metrics dict is
printed and optionally saved as JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry import distance
from .config import IsaacProjectConfig
from .goal_reaching_task import build_environment


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Isaac Lab evaluation entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO policy on the Isaac Lab goal-reaching task."
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="path to the trained RSL-RL checkpoint")
    parser.add_argument("--episodes", type=int, default=20, help="number of eval episodes")
    parser.add_argument("--headless", action="store_true", help="run Isaac Sim without the GUI")
    parser.add_argument("--output", type=str, default=None, help="write metrics JSON to this path")
    return parser.parse_args()


def evaluate(config: IsaacProjectConfig, checkpoint: str, n_episodes: int,
             headless: bool = True) -> dict[str, float]:
    """Run n_episodes evaluation episodes and return a metrics dict.

    SCAFFOLD: the RSL-RL model-load + inference API differs across Isaac Lab
    versions; fill the version-specific imports on the remote box. Do NOT call
    this on the local laptop.
    """
    env = build_environment(config, headless=headless)
    from rsl_rl.runners import OnPolicyRunner  # type: ignore

    runner = OnPolicyRunner(env=env, train_cfg={}, log_dir=None)
    runner.load(path=checkpoint)

    successes = 0
    collisions = 0
    total_reward = 0.0
    total_steps = 0
    total_path = 0.0
    total_straight = 0.0

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_steps = 0
        prev_pos: np.ndarray | None = None
        start_pos: np.ndarray | None = None
        goal_pos: np.ndarray | None = None
        reached = False
        collided = False
        while not done:
            action = runner.alg.actor.get_action(obs)  # version-specific
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            # Path/straight-line bookkeeping (positions read from info on remote).
            pos = info.get("position")
            if pos is not None:
                if prev_pos is not None:
                    total_path += float(distance(prev_pos[:2], pos[:2]))
                prev_pos = np.asarray(pos)
                if start_pos is None:
                    start_pos = np.asarray(pos)
                goal_pos = np.asarray(info.get("goal", goal_pos))
            reached = reached or bool(info.get("reached", False))
            collided = collided or bool(info.get("collided", False))
            done = bool(terminated) or bool(truncated)
        if start_pos is not None and goal_pos is not None:
            total_straight += float(distance(start_pos[:2], goal_pos[:2]))
        successes += int(reached)
        collisions += int(collided)
        total_reward += ep_reward
        total_steps += ep_steps

    metrics = {
        "success_rate": successes / n_episodes,
        "mean_reward": total_reward / n_episodes,
        "mean_episode_length": total_steps / n_episodes,
        "path_efficiency": (total_straight / total_path) if total_path > 0 else 0.0,
        "collision_rate": collisions / n_episodes,
    }
    env.close()
    return metrics


def save_metrics(metrics: dict[str, float], path: str) -> None:
    """Write the metrics dict to a JSON file (pretty-printed)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> None:
    """CLI entry point. Run on the remote GPU machine only."""
    args = _parse_args()
    config = IsaacProjectConfig()
    metrics = evaluate(config, args.checkpoint, args.episodes, headless=args.headless)
    print(json.dumps(metrics, indent=2))
    if args.output:
        save_metrics(metrics, args.output)


if __name__ == "__main__":
    # Guarded: only runs when invoked explicitly on the remote box.
    main()