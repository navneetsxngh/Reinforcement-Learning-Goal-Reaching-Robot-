"""CLI: train a PPO policy on the Gymnasium goal-reaching environment.

Thin wrapper around src.training.train_ppo using the default ProjectConfig.
Run from the project root after installing the heavy dependencies
(gymnasium, stable-baselines3, torch, tensorboard).

Usage:
    python -m scripts.train
    python -m scripts.train --total-timesteps 200000
    python -m scripts.train --render           # render the training env (slow)

Checkpoint/eval frequencies are measured in ENV STEPS (see src.training).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import sys

# Make `src` importable when run as `python -m scripts.train` from the root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig  # noqa: E402
from src.training import train_ppo  # noqa: E402


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(description="Train PPO on the goal-reaching Gymnasium env.")
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="override total training timesteps")
    parser.add_argument("--seed", type=int, default=None, help="override training seed")
    parser.add_argument("--render", action="store_true",
                        help="render the training env (matplotlib); slows training")
    parser.add_argument("--log-dir", type=str, default=None, help="override TensorBoard log dir")
    parser.add_argument("--model-dir", type=str, default=None, help="override model output dir")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ProjectConfig:
    """Build a ProjectConfig applying CLI overrides."""
    cfg = ProjectConfig()
    overrides = {}
    if args.total_timesteps is not None or args.seed is not None or args.log_dir is not None or args.model_dir is not None:
        training = cfg.training
        if args.total_timesteps is not None:
            training = replace(training, total_timesteps=args.total_timesteps)
        if args.seed is not None:
            training = replace(training, seed=args.seed)
        if args.log_dir is not None:
            training = replace(training, log_dir=args.log_dir)
        if args.model_dir is not None:
            training = replace(training, model_dir=args.model_dir)
        overrides["training"] = training
    if args.render:
        overrides["env"] = replace(cfg.env, render_mode="matplotlib")
    return replace(cfg, **overrides) if overrides else cfg


def main() -> None:
    """Entry point: build config, ensure dirs, train PPO."""
    args = _parse_args()
    config = build_config(args)
    config.ensure_dirs()
    print(f"Training PPO for {config.training.total_timesteps} env steps...")
    print(f"  checkpoint every {config.training.checkpoint_freq} env steps")
    print(f"  eval every {config.training.eval_freq} env steps")
    print(f"  logs -> {config.training.log_dir}, models -> {config.training.model_dir}")
    train_ppo(config)
    print("Training complete. Final model saved to",
          Path(config.training.model_dir) / "ppo_final")


if __name__ == "__main__":
    main()