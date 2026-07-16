"""CLI: run a few PyBullet episodes with a trained (or random) policy.

Loads a saved Stable-Baselines3 model if --model is given, otherwise acts with
random actions, and rolls out N episodes in the PyBullet environment. Useful for
visually inspecting the physics env (use --gui).

Requires pybullet installed and assets/robot.urdf present. Run from project root:
    python -m scripts.run_pybullet --gui --episodes 3
    python -m scripts.run_pybullet --model models/ppo_final --episodes 5

No execution at import time; the user runs this later.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `src` importable when run as `python -m scripts.run_pybullet` from the root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PyBulletConfig  # noqa: E402
from src.pybullet_environment import PyBulletGoalEnv  # noqa: E402


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for a PyBullet rollout."""
    parser = argparse.ArgumentParser(description="Run PyBullet goal-reaching episodes.")
    parser.add_argument("--model", type=str, default=None,
                        help="optional path to a saved SB3 model")
    parser.add_argument("--episodes", type=int, default=3, help="number of episodes to run")
    parser.add_argument("--seed", type=int, default=0, help="base seed for episode resets")
    parser.add_argument("--gui", action="store_true",
                        help="open the PyBullet GUI (human mode); headless otherwise")
    return parser.parse_args()


def _load_policy(model_path: str | None):
    """Load an SB3 model if a path is given, else None (random actions used)."""
    if model_path is None:
        return None
    from stable_baselines3 import PPO

    return PPO.load(model_path)


def main() -> None:
    """Entry point: build the PyBullet env, roll out episodes, print summaries."""
    args = _parse_args()
    urdf = Path(PyBulletConfig().urdf_path)
    if not urdf.exists():
        print(f"ERROR: robot URDF not found at {urdf}. Create assets/robot.urdf first.")
        return

    env = PyBulletGoalEnv(render_mode="human" if args.gui else None)
    policy = _load_policy(args.model)

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        ep_reward = 0.0
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            if policy is not None:
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action = env.action_space.sample()
            obs, reward, terminated, truncated, step_info = env.step(action)
            ep_reward += float(reward)
            steps += 1
        outcome = "reached" if step_info.get("reached") else (
            "collided" if step_info.get("collided") else "truncated"
        )
        print(f"Episode {ep + 1}: steps={steps} reward={ep_reward:.2f} outcome={outcome}")

    env.close()


if __name__ == "__main__":
    main()