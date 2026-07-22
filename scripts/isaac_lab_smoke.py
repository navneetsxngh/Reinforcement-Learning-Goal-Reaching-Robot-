"""Launch and smoke-test the AMR4WD randomized-obstacle Isaac Lab task."""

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
parser.add_argument("--seed", type=int, default=20260716)
parser.add_argument(
    "--action_mode",
    choices=("forward", "random"),
    default="forward",
    help="Fixed forward probe or seeded random-policy smoke test.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("reports/amr4wd_isaac_lab_smoke.json"),
)
parser.add_argument(
    "--obstacle_mode",
    choices=("curriculum", "random", "max"),
    default="curriculum",
    help="Initial obstacle curriculum, full random 1..max range, or all slots active.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

trace("before-app-launcher")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
trace("after-app-launcher")

import torch  # noqa: E402

from src.isaac_lab.deployment_contract import ACTION_CONTRACT_VERSION  # noqa: E402
from src.isaac_lab.direct_goal_env import AMR4WDNavigationEnv, AMR4WDNavigationEnvCfg  # noqa: E402


def main() -> None:
    if args.num_envs < 1 or args.steps < 1:
        raise ValueError("num_envs and steps must be positive")
    trace("before-config")
    cfg = AMR4WDNavigationEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.randomize_full_obstacle_range = args.obstacle_mode == "random"
    cfg.force_max_obstacles = args.obstacle_mode == "max"
    trace("before-env")
    env = AMR4WDNavigationEnv(cfg=cfg)
    trace("after-env")
    observations, _ = env.reset()
    trace("after-reset")
    start_position = (env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).clone()
    print(f"SMOKE_OBSERVATION_SHAPE={tuple(observations['policy'].shape)}")
    print(f"SMOKE_WHEEL_JOINTS={env.robot.data.joint_names}")
    generator = torch.Generator(device=env.device)
    generator.manual_seed(args.seed)
    action_min = torch.full((2,), float("inf"), device=env.device)
    action_max = torch.full((2,), float("-inf"), device=env.device)
    done_count = 0
    all_finite = True
    for _ in range(args.steps):
        if args.action_mode == "random":
            actions = 2.0 * torch.rand(
                (args.num_envs, 2), device=env.device, generator=generator
            ) - 1.0
        else:
            actions = torch.zeros((args.num_envs, 2), device=env.device)
            actions[:, 0] = 0.35
        action_min = torch.minimum(action_min, actions.amin(dim=0))
        action_max = torch.maximum(action_max, actions.amax(dim=0))
        observations, reward, terminated, truncated, _ = env.step(actions)
        policy_observation = observations["policy"]
        if tuple(policy_observation.shape) != (args.num_envs, cfg.observation_space):
            raise RuntimeError(f"Unexpected observation shape: {tuple(policy_observation.shape)}")
        finite_now = all(
            bool(torch.isfinite(value).all().item())
            for value in (
                actions,
                policy_observation,
                reward,
                env.robot.data.root_state_w,
                env.robot.data.joint_pos,
                env.robot.data.joint_vel,
                env._wheel_velocity_targets,
            )
        )
        all_finite = all_finite and finite_now
        if not finite_now:
            raise RuntimeError("Random-policy smoke detected non-finite simulation values")
        done_count += int((terminated | truncated).sum().item())
    local_position = env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    results = {
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "observation_shape": list(observations["policy"].shape),
        "wheel_joints": list(env.robot.data.joint_names),
        "start_positions_m": start_position.detach().cpu().tolist(),
        "final_positions_m": local_position.detach().cpu().tolist(),
        "displacement_m": (local_position - start_position).detach().cpu().tolist(),
        "joint_velocities_rad_s": env.robot.data.joint_vel.detach().cpu().tolist(),
        "root_heights_m": env.robot.data.root_pos_w[:, 2].detach().cpu().tolist(),
        "joint_velocity_targets_rad_s": env.robot.data.joint_vel_target.detach().cpu().tolist(),
        "reward_mean": reward.mean().item(),
        "done_count": done_count,
        "steps": args.steps,
        "seed": args.seed,
        "action_mode": args.action_mode,
        "obstacle_mode": args.obstacle_mode,
        "action_shape": [args.num_envs, 2],
        "action_min": action_min.detach().cpu().tolist(),
        "action_max": action_max.detach().cpu().tolist(),
        "all_values_finite": all_finite,
    }
    results["active_obstacle_counts"] = env._obstacle_active.sum(dim=1).detach().cpu().tolist()
    results["robot"] = "amr4wd_research_platform"
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"ISAAC_SMOKE_PASS={output}")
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
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
