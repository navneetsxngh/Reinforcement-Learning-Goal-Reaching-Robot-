"""Train PPO on the physical Isaac Lab differential-drive goal-reaching task."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRACE_PATH = ROOT / "reports" / "isaac_lab_training_trace.txt"


def trace(message: str) -> None:
    """Persist progress because scheduled Isaac jobs can lose standard output."""
    with TRACE_PATH.open("a", encoding="utf-8") as trace_file:
        trace_file.write(message + "\n")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_iterations", type=int, default=250)
parser.add_argument("--seed", type=int, default=20260716)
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
    """Create environment, run PPO, save reproducibility metadata and final checkpoint."""
    trace("main-start")
    torch.manual_seed(args.seed)
    env_cfg = DiffDriveGoalEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent_cfg = DiffDriveGoalPPORunnerCfg()
    agent_cfg.max_iterations = args.max_iterations
    agent_cfg.seed = args.seed
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = ROOT / "logs" / "isaac_lab_rsl_rl" / agent_cfg.experiment_name / timestamp
    log_dir.mkdir(parents=True, exist_ok=False)
    trace("before-environment")
    environment = DiffDriveGoalEnv(cfg=env_cfg)
    trace("after-environment")
    environment = RslRlVecEnvWrapper(environment, clip_actions=agent_cfg.clip_actions)
    trace("after-wrapper")
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    trace("after-runner")

    started = time.perf_counter()
    trace("before-learn")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    trace("after-learn")
    final_checkpoint = log_dir / "model_final.pt"
    runner.save(str(final_checkpoint))
    elapsed_seconds = time.perf_counter() - started
    summary = {
        "framework": "Isaac Lab 2.3.2 + Isaac Sim 5.1 + RSL-RL",
        "task": "physical differential-drive goal reaching",
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "steps_per_env_per_iteration": agent_cfg.num_steps_per_env,
        "total_environment_steps": args.num_envs * args.max_iterations * agent_cfg.num_steps_per_env,
        "elapsed_seconds": elapsed_seconds,
        "final_checkpoint": str(final_checkpoint),
        "domain_randomization": {
            "motor_strength": [env_cfg.motor_strength_min, env_cfg.motor_strength_max],
            "independent_wheel_motor_gains": True,
            "action_lag_alpha": [env_cfg.action_lag_alpha_min, env_cfg.action_lag_alpha_max],
            "observation_noise_std": env_cfg.observation_noise_std,
            "observation_bias_std": env_cfg.observation_bias_std,
        },
    }
    (log_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "reports" / "latest_isaac_lab_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    environment.close()
    trace("main-complete")


if __name__ == "__main__":
    try:
        TRACE_PATH.write_text("module-start\n", encoding="utf-8")
        main()
    except BaseException:
        (ROOT / "reports" / "isaac_lab_training_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
