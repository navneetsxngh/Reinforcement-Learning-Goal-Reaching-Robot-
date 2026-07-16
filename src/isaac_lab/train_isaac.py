"""Train the PPO policy on the Isaac Lab goal-reaching task (scaffold entry point).

Run ONLY on a remote GPU machine with Isaac Sim + Isaac Lab installed. The local
laptop does not have the GPU or the Isaac stack; this module imports cleanly here
for inspection and documents the remote run.

Usage on the remote box:
    python -m src.isaac_lab.train_isaac --headless --total-timesteps 100000

The chosen RL library is RSL-RL (the PPO implementation shipped with Isaac Lab).
The observation/action contract matches the local Gymnasium env, so a model
trained locally can be loaded as a warm start.
"""
from __future__ import annotations

import argparse
from typing import Any

from .config import IsaacProjectConfig
from .goal_reaching_task import build_environment, task_descriptor


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Isaac Lab training entry point."""
    parser = argparse.ArgumentParser(description="Train PPO on the Isaac Lab goal-reaching task.")
    parser.add_argument("--headless", action="store_true", help="run Isaac Sim without the GUI")
    parser.add_argument("--total-timesteps", type=int, default=None, help="override total timesteps")
    parser.add_argument("--num-envs", type=int, default=None, help="override parallel env count")
    parser.add_argument("--seed", type=int, default=None, help="override training seed")
    return parser.parse_args()


def _build_config(args: argparse.Namespace) -> IsaacProjectConfig:
    """Build an IsaacProjectConfig, applying CLI overrides."""
    from dataclasses import replace

    cfg = IsaacProjectConfig()
    overrides: dict[str, Any] = {}
    if args.total_timesteps is not None:
        overrides["training"] = replace(cfg.training, total_timesteps=args.total_timesteps)
    if args.num_envs is not None:
        overrides["scene"] = replace(cfg.scene, num_envs=args.num_envs)
    if args.seed is not None:
        overrides["training"] = replace(
            overrides.get("training", cfg.training), seed=args.seed
        )
    return replace(cfg, **overrides) if overrides else cfg


def train(config: IsaacProjectConfig, headless: bool = True) -> None:
    """Build the Isaac Lab env and run PPO training via RSL-RL.

    SCAFFOLD: the exact RSL-RL runner API differs across Isaac Lab versions. The
    steps below are the canonical pattern; fill the version-specific imports on
    the remote box. Do NOT call this on the local laptop.
    """
    env = build_environment(config, headless=headless)
    # Lazy import: rsl-rl is installed alongside Isaac Lab on the remote box.
    from rsl_rl.runners import OnPolicyRunner  # type: ignore

    runner = OnPolicyRunner(env=env, train_cfg=_rsl_train_cfg(config), log_dir=None)
    runner.learn(num_learning_iterations=_iterations(config))
    runner.save(path=config.training.checkpoint_dir)
    env.close()


def _rsl_train_cfg(config: IsaacProjectConfig) -> dict[str, Any]:
    """Return a minimal RSL-RL train cfg dict documenting the PPO hyperparameters."""
    return {
        "algorithm": {"name": "PPO"},
        "policy": {"class_name": "ActorCritic", "init_noise_std": 0.3},
        "num_steps_per_env": config.training.n_steps,
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "gamma": config.training.gamma,
        "seed": config.training.seed,
    }


def _iterations(config: IsaacProjectConfig) -> int:
    """Approximate number of PPO updates for the requested total timesteps."""
    steps_per_iter = config.training.n_steps * config.scene.num_envs
    if steps_per_iter <= 0:
        return 0
    return max(1, config.training.total_timesteps // steps_per_iter)


def main() -> None:
    """CLI entry point. Run on the remote GPU machine only."""
    args = _parse_args()
    config = _build_config(args)
    print(task_descriptor())
    train(config, headless=args.headless)


if __name__ == "__main__":
    # Guarded: only runs when invoked explicitly on the remote box.
    main()