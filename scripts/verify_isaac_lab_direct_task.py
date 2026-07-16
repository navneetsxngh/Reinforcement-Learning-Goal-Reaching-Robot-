"""Verify actual Isaac Lab DirectRLEnv task before making simulation claims.

Run only through a full Isaac Lab install.  This does not train, tune, or
evaluate success rates.  It proves that the checked-in USD asset is loaded as
an Isaac Lab ``DirectRLEnv``, accepts five-dimensional observations and two
actions, and produces physical wheel/root motion.  Pass ``--checkpoint`` to
also prove that an RSL-RL checkpoint loads and emits finite actions.

Example (remote Windows):

    D:\\IsaacLab\\isaaclab.bat -p scripts\\verify_isaac_lab_direct_task.py \
      --headless --num_envs 4 --steps 96 \
      --checkpoint C:\\Users\\dhira\\rl-goal-reaching\\logs\\isaac_lab_rsl_rl\\2026-07-16_15-31-44\\model_final.pt
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4, help="Parallel environments for proof run.")
parser.add_argument("--steps", type=int, default=96, help="Bounded action steps for physics probe.")
parser.add_argument("--checkpoint", type=Path, help="Optional RSL-RL model_final.pt to load.")
parser.add_argument("--policy_steps", type=int, default=8, help="Inference steps after policy load.")
parser.add_argument(
    "--output",
    type=Path,
    default=Path("reports/isaac_lab_direct_task_verification.json"),
    help="Project-relative JSON evidence report.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import DirectRLEnv  # noqa: E402

from src.isaac_lab.deployment_contract import normalized_action_to_wheel_efforts_nm  # noqa: E402
from src.isaac_lab.direct_goal_env import (  # noqa: E402
    DIFF_DRIVE_USD_PATH,
    DiffDriveGoalEnv,
    DiffDriveGoalEnvCfg,
)


def _sha256(path: Path) -> str:
    """Hash asset in chunks, so report identifies exact checked-in USD."""
    digest = hashlib.sha256()
    with path.open("rb") as asset_file:
        for chunk in iter(lambda: asset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_xy(env: DiffDriveGoalEnv) -> torch.Tensor:
    """Return physical root positions relative to each cloned environment."""
    return env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]


def _json_tensor(value: torch.Tensor) -> list[Any]:
    """Convert Isaac tensors to stable JSON arrays."""
    return value.detach().cpu().tolist()


def _load_policy(
    env: DiffDriveGoalEnv, checkpoint: Path, policy_steps: int
) -> dict[str, object]:
    """Load exact RSL-RL runner shape used by evaluator; record inference proof."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if policy_steps < 1:
        raise ValueError("policy_steps must be at least 1")

    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from src.isaac_lab.rsl_rl_goal_cfg import DiffDriveGoalPPORunnerCfg

    runner_cfg = DiffDriveGoalPPORunnerCfg()
    runner_cfg.device = str(env.cfg.sim.device)
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))
    wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.device)

    env.reset()
    observations = wrapped.get_observations()
    action_samples: list[list[float]] = []
    done_count = 0
    for _ in range(policy_steps):
        with torch.no_grad():
            policy_actions = policy(observations)
            if tuple(policy_actions.shape) != (env.num_envs, env.cfg.action_space):
                raise RuntimeError(
                    "Policy action shape mismatch: "
                    f"expected {(env.num_envs, env.cfg.action_space)}, got {tuple(policy_actions.shape)}"
                )
            if not bool(torch.isfinite(policy_actions).all().item()):
                raise RuntimeError("Loaded policy returned non-finite actions")
            action_samples.append(_json_tensor(policy_actions[0]))
            observations, _, dones, _ = wrapped.step(policy_actions)
            done_count += int(dones.sum().item())
    # Wrapper owns no independent simulator state; caller closes env once.
    return {
        "requested": True,
        "checkpoint": str(checkpoint.resolve()),
        "loaded": True,
        "policy_steps": policy_steps,
        "action_shape": [env.num_envs, env.cfg.action_space],
        "all_actions_finite": True,
        "first_environment_action_samples": action_samples,
        "done_events_during_probe": done_count,
    }


def main() -> None:
    """Run deterministic task/asset/action/policy integration checks."""
    if args.num_envs < 1:
        raise ValueError("num_envs must be at least 1")
    if args.steps < 1:
        raise ValueError("steps must be at least 1")

    asset_path = Path(DIFF_DRIVE_USD_PATH)
    if not asset_path.is_file():
        raise FileNotFoundError(f"Direct task USD asset missing: {asset_path}")

    cfg = DiffDriveGoalEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 20260716
    env = DiffDriveGoalEnv(cfg=cfg)
    try:
        observations, _ = env.reset()
        policy_obs = observations["policy"]
        expected_observation_shape = (args.num_envs, cfg.observation_space)
        if tuple(policy_obs.shape) != expected_observation_shape:
            raise RuntimeError(
                f"Observation shape mismatch: expected {expected_observation_shape}, got {tuple(policy_obs.shape)}"
            )
        if not bool(torch.isfinite(policy_obs).all().item()):
            raise RuntimeError("Initial direct-task observations contain non-finite values")

        wheel_names = list(env.robot.data.joint_names)
        detected_wheels = [name for name in wheel_names if name.endswith("wheel_joint")]
        if set(detected_wheels) != {"left_wheel_joint", "right_wheel_joint"}:
            raise RuntimeError(f"Unexpected direct-task wheel joints: {detected_wheels}")

        start_xy = _local_xy(env).clone()
        commanded_action = torch.zeros((args.num_envs, cfg.action_space), device=env.device)
        commanded_action[:, 0] = 0.35
        commanded_action[:, 1] = 0.15
        rewards: list[float] = []
        done_events = 0
        for _ in range(args.steps):
            observations, reward, terminated, truncated, _ = env.step(commanded_action)
            rewards.append(float(reward.mean().item()))
            done_events += int((terminated | truncated).sum().item())
        final_xy = _local_xy(env)
        displacement = final_xy - start_xy
        displacement_norm = torch.linalg.vector_norm(displacement, dim=-1)
        max_displacement_m = float(displacement_norm.max().item())
        if max_displacement_m <= 0.005:
            raise RuntimeError(
                "Direct task accepted actions but produced no measurable physical root motion "
                f"(max displacement={max_displacement_m:.6f} m)"
            )
        max_wheel_velocity_rad_s = float(torch.abs(env.robot.data.joint_vel).max().item())
        if max_wheel_velocity_rad_s <= 0.01:
            raise RuntimeError("Direct task produced no measurable wheel-joint velocity")

        policy_proof: dict[str, object]
        if args.checkpoint is None:
            policy_proof = {"requested": False, "loaded": False}
        else:
            policy_proof = _load_policy(env, args.checkpoint, args.policy_steps)

        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": 1,
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "verification_passed": True,
            "task": {
                "class": f"{type(env).__module__}.{type(env).__qualname__}",
                "is_direct_rl_env": isinstance(env, DirectRLEnv),
                "asset_usd_path": str(asset_path.resolve()),
                "asset_usd_sha256": _sha256(asset_path),
                "asset_usd_bytes": asset_path.stat().st_size,
                "all_articulation_joint_names": wheel_names,
                "wheel_joint_names": detected_wheels,
            },
            "configuration": {
                "num_envs": args.num_envs,
                "action_space": cfg.action_space,
                "observation_space": cfg.observation_space,
                "sim_dt_s": cfg.sim.dt,
                "control_dt_s": env.step_dt,
                "asset_action_contract": "[normalized_forward_effort, normalized_turn_effort]",
            },
            "observation_probe": {
                "shape": list(policy_obs.shape),
                "dtype": str(policy_obs.dtype),
                "all_finite": True,
                "first_observation": _json_tensor(policy_obs[0]),
            },
            "action_physics_probe": {
                "requested_normalized_action": _json_tensor(commanded_action[0]),
                "nominal_wheel_efforts_nm": normalized_action_to_wheel_efforts_nm(
                    _json_tensor(commanded_action[0])
                ).tolist(),
                "steps": args.steps,
                "post_lag_action_first_environment": _json_tensor(env._actions[0]),
                "motor_strength_first_environment": _json_tensor(env._motor_strength[0]),
                "start_xy_m": _json_tensor(start_xy),
                "final_xy_m": _json_tensor(final_xy),
                "displacement_xy_m": _json_tensor(displacement),
                "max_displacement_m": max_displacement_m,
                "max_wheel_velocity_rad_s": max_wheel_velocity_rad_s,
                "mean_rewards": rewards,
                "done_events": done_events,
            },
            "policy_load_probe": policy_proof,
        }
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"DIRECT_TASK_VERIFICATION_PASS={output}")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        error_path = ROOT / "reports" / "isaac_lab_direct_task_verification_error.txt"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
