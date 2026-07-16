"""Evaluate an RSL-RL checkpoint on 20 held-out Isaac Lab physics episodes."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Absolute path to model_final.pt")
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--seed_base", type=int, default=91000)
parser.add_argument("--motor_strength_min", type=float, default=None)
parser.add_argument("--motor_strength_max", type=float, default=None)
parser.add_argument("--action_lag_alpha", type=float, default=None)
parser.add_argument("--observation_noise_std", type=float, default=None)
parser.add_argument(
    "--output",
    default="reports/isaac_lab_20_unseen_episodes.json",
    help="Project-relative JSON report path.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from src.isaac_lab.direct_goal_env import DiffDriveGoalEnv, DiffDriveGoalEnvCfg  # noqa: E402
from src.isaac_lab.rsl_rl_goal_cfg import DiffDriveGoalPPORunnerCfg  # noqa: E402


def main() -> None:
    """Run deterministic policy inference without using training episode seeds."""
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    env_cfg = DiffDriveGoalEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed_base
    if args.motor_strength_min is not None:
        env_cfg.motor_strength_min = args.motor_strength_min
    if args.motor_strength_max is not None:
        env_cfg.motor_strength_max = args.motor_strength_max
    if args.action_lag_alpha is not None:
        env_cfg.action_lag_alpha_min = args.action_lag_alpha
        env_cfg.action_lag_alpha_max = args.action_lag_alpha
    if args.observation_noise_std is not None:
        env_cfg.observation_noise_std = args.observation_noise_std
    agent_cfg = DiffDriveGoalPPORunnerCfg()
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    base_env = DiffDriveGoalEnv(cfg=env_cfg)
    environment = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=base_env.device)

    results: list[dict[str, object]] = []
    for episode_index in range(args.episodes):
        episode_seed = args.seed_base + episode_index
        torch.manual_seed(episode_seed)
        base_env.reset()
        observations = environment.get_observations()
        start = (base_env.robot.data.root_pos_w[0, :2] - base_env.scene.env_origins[0, :2]).detach().cpu().tolist()
        goal = base_env._goal_positions[0].detach().cpu().tolist()
        trajectory = [start]
        started = time.perf_counter()
        for step in range(base_env.max_episode_length):
            # `inference_mode` makes tensors immutable for later Isaac reset
            # writes; `no_grad` keeps evaluation cheap without that restriction.
            with torch.no_grad():
                actions = policy(observations)
                observations, _, dones, _ = environment.step(actions)
            position = (base_env.robot.data.root_pos_w[0, :2] - base_env.scene.env_origins[0, :2]).detach().cpu().tolist()
            trajectory.append(position)
            if bool(dones[0].item()):
                break
        elapsed = time.perf_counter() - started
        results.append(
            {
                "episode": episode_index + 1,
                "seed": episode_seed,
                "success": bool(base_env.completed_success[0].item()),
                "boundary_failure": bool(base_env.completed_boundary_failure[0].item()),
                "final_distance_m": float(base_env.completed_terminal_distance[0].item()),
                "steps": step + 1,
                "inference_and_sim_seconds": elapsed,
                "start_m": start,
                "goal_m": goal,
                "trajectory_m": trajectory,
            }
        )

    success_rate = sum(bool(item["success"]) for item in results) / len(results)
    report = {
        "task": "Isaac Lab physical differential-drive goal reaching",
        "checkpoint": str(checkpoint),
        "held_out_seed_base": args.seed_base,
        "evaluation_randomization": {
            "motor_strength": [env_cfg.motor_strength_min, env_cfg.motor_strength_max],
            "action_lag_alpha": [env_cfg.action_lag_alpha_min, env_cfg.action_lag_alpha_max],
            "observation_noise_std": env_cfg.observation_noise_std,
        },
        "episodes": results,
        "summary": {
            "episode_count": len(results),
            "success_rate": success_rate,
            "mean_final_distance_m": sum(float(item["final_distance_m"]) for item in results) / len(results),
            "mean_steps": sum(int(item["steps"]) for item in results) / len(results),
            "boundary_failures": sum(bool(item["boundary_failure"]) for item in results),
        },
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    environment.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        (ROOT / "reports" / "isaac_lab_evaluation_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
