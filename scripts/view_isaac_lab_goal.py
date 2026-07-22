"""View the trained AMR4WD policy in one randomized Isaac Sim layout."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episode_seed", type=int, default=91000)
parser.add_argument("--real_time", action="store_true")
parser.add_argument("--hold_seconds", type=float, default=180.0)
parser.add_argument(
    "--obstacle_mode",
    choices=("maximum", "random", "none"),
    default="maximum",
    help="maximum stress layout, normal random layout, or obstacle-free goal demo.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from src.isaac_lab.direct_goal_env import AMR4WDNavigationEnv, AMR4WDNavigationEnvCfg  # noqa: E402
from src.isaac_lab.rsl_rl_goal_cfg import AMR4WDPPORunnerCfg  # noqa: E402


def main() -> None:
    """Run one deterministic, maximum-obstacle episode in visible Isaac Sim."""
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    torch.manual_seed(args.episode_seed)
    env_cfg = AMR4WDNavigationEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.episode_seed
    env_cfg.force_max_obstacles = args.obstacle_mode == "maximum"
    env_cfg.randomize_full_obstacle_range = args.obstacle_mode == "random"
    if args.obstacle_mode == "none":
        env_cfg.min_obstacles = 0
        env_cfg.max_obstacles = 0
    agent_cfg = AMR4WDPPORunnerCfg()
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    base_env = AMR4WDNavigationEnv(cfg=env_cfg)
    environment = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=base_env.device)
    base_env.reset()
    observations = environment.get_observations()
    for _ in range(base_env.max_episode_length):
        if not simulation_app.is_running():
            break
        started = time.perf_counter()
        with torch.no_grad():
            actions = policy(observations)
            observations, _, dones, _ = environment.step(actions)
        if bool(dones[0].item()):
            break
        if args.real_time:
            time.sleep(max(0.0, base_env.step_dt - (time.perf_counter() - started)))
    deadline = time.monotonic() + max(0.0, args.hold_seconds)
    while time.monotonic() < deadline:
        simulation_app.update()
        time.sleep(0.01)
    environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
