"""Launch and smoke-test physical differential-drive Isaac Lab environment."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRACE_PATH = ROOT / "reports" / "isaac_lab_smoke_trace.txt"


def trace(message: str) -> None:
    """Write progress outside Isaac stdout, which Windows scheduled tasks can drop."""
    with TRACE_PATH.open("a", encoding="utf-8") as trace_file:
        trace_file.write(message + "\n")


TRACE_PATH.write_text("module-start\n", encoding="utf-8")
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

trace("before-app-launcher")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
trace("after-app-launcher")

import torch  # noqa: E402

from src.isaac_lab.direct_goal_env import DiffDriveGoalEnv, DiffDriveGoalEnvCfg  # noqa: E402


def main() -> None:
    trace("before-config")
    cfg = DiffDriveGoalEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 20260716
    trace("before-env")
    env = DiffDriveGoalEnv(cfg=cfg)
    trace("after-env")
    observations, _ = env.reset()
    trace("after-reset")
    start_position = (env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).clone()
    print(f"SMOKE_OBSERVATION_SHAPE={tuple(observations['policy'].shape)}")
    print(f"SMOKE_WHEEL_JOINTS={env.robot.data.joint_names}")
    actions = torch.zeros((args.num_envs, 2), device=env.device)
    actions[:, 0] = 0.35
    for _ in range(args.steps):
        observations, reward, terminated, truncated, _ = env.step(actions)
    local_position = env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    results = {
        "observation_shape": list(observations["policy"].shape),
        "wheel_joints": list(env.robot.data.joint_names),
        "start_positions_m": start_position.detach().cpu().tolist(),
        "final_positions_m": local_position.detach().cpu().tolist(),
        "displacement_m": (local_position - start_position).detach().cpu().tolist(),
        "joint_velocities_rad_s": env.robot.data.joint_vel.detach().cpu().tolist(),
        "root_heights_m": env.robot.data.root_pos_w[:, 2].detach().cpu().tolist(),
        "joint_velocity_targets_rad_s": env.robot.data.joint_vel_target.detach().cpu().tolist(),
        "reward_mean": reward.mean().item(),
        "done_count": int((terminated | truncated).sum().item()),
        "steps": args.steps,
    }
    (ROOT / "reports" / "isaac_lab_smoke_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    env.close()


if __name__ == "__main__":
    try:
        trace("before-main")
        main()
        trace("after-main")
    except BaseException:
        (ROOT / "reports" / "isaac_lab_smoke_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
