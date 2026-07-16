"""CLI: evaluate a trained PPO policy on the Gymnasium goal-reaching environment.

Loads a saved Stable-Baselines3 model and runs N episodes, printing and
optionally saving metrics (JSON/CSV) via src.evaluation.

Usage (from project root, after installing deps):
    python -m scripts.evaluate --model models/ppo_final --episodes 20
    python -m scripts.evaluate --model models/best/best_model --json metrics.json

No training or simulation runs at import time; the user runs this later.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `src` importable when run as `python -m scripts.evaluate` from the root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig  # noqa: E402
from src.evaluation import evaluate_policy, save_csv, save_json  # noqa: E402
from src.training import build_env  # noqa: E402


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO policy.")
    parser.add_argument("--model", type=str, required=True,
                        help="path to the saved SB3 model (no .zip extension needed)")
    parser.add_argument("--episodes", type=int, default=20, help="number of eval episodes")
    parser.add_argument("--seed", type=int, default=0, help="base seed; episode i uses seed+i")
    parser.add_argument("--deterministic", action="store_true", default=True,
                        help="use deterministic actions (default true)")
    parser.add_argument("--json", type=str, default=None, help="write metrics JSON to this path")
    parser.add_argument("--csv", type=str, default=None, help="write metrics CSV to this path")
    parser.add_argument("--render", action="store_true",
                        help="render episodes (matplotlib); slow and optional")
    return parser.parse_args()


def load_model(model_path: str):
    """Load a Stable-Baselines3 PPO model. Imports SB3 lazily."""
    from stable_baselines3 import PPO

    return PPO.load(model_path)


def main() -> None:
    """Entry point: load model, build eval env, run episodes, print/save metrics."""
    args = _parse_args()
    config = ProjectConfig()
    render_mode = "matplotlib" if args.render else None
    env = build_env(config, render_mode=render_mode)

    model = load_model(args.model)
    metrics = evaluate_policy(
        model, env, n_episodes=args.episodes, seed=args.seed,
        deterministic=args.deterministic,
    )
    env.close()

    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    if args.json:
        save_json(metrics, args.json)
        print(f"Saved JSON -> {args.json}")
    if args.csv:
        save_csv(metrics, args.csv)
        print(f"Saved CSV -> {args.csv}")


if __name__ == "__main__":
    main()