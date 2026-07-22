"""Verify actual Isaac Lab DirectRLEnv task before making simulation claims.

Run only through a full Isaac Lab install.  This does not train, tune, or
evaluate success rates.  It proves that the checked-in USD asset is loaded as
an Isaac Lab ``DirectRLEnv``, accepts 13-dimensional observations and two
actions, and produces physical four-wheel/root motion. Pass ``--checkpoint`` to
also prove that an RSL-RL checkpoint loads and emits finite actions.

Example (remote Windows):

    D:\\IsaacLab\\isaaclab.bat -p scripts\\verify_isaac_lab_direct_task.py \
      --headless --num_envs 4 --steps 96 \
      --checkpoint C:\\Users\\dhira\\rl-goal-reaching\\logs\\isaac_lab_rsl_rl\\2026-07-16_15-31-44\\model_final.pt
"""

from __future__ import annotations

import argparse
import hashlib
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
    "--viewport_screenshot",
    type=Path,
    help="Optional PNG captured from the active interactive viewport; incompatible with --headless.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("reports/amr4wd_direct_task_verification.json"),
    help="Project-relative JSON evidence report.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import DirectRLEnv  # noqa: E402

from src.isaac_lab import AMR4WD_TASK_ID  # noqa: E402
from src.isaac_lab.amr4wd_asset import AMR4WD_USD_PATH, AMR4WD_WHEEL_JOINTS  # noqa: E402
from src.isaac_lab.deployment_contract import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    normalized_action_to_body_twist,
    normalized_action_to_four_wheel_velocities_rad_s,
)
from src.isaac_lab.direct_goal_env import (  # noqa: E402
    AMR4WDNavigationEnv,
    AMR4WDNavigationEnvCfg,
)


def _sha256(path: Path) -> str:
    """Hash asset in chunks, so report identifies exact checked-in USD."""
    digest = hashlib.sha256()
    with path.open("rb") as asset_file:
        for chunk in iter(lambda: asset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_xy(env: AMR4WDNavigationEnv) -> torch.Tensor:
    """Return physical root positions relative to each cloned environment."""
    return env.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]


def _json_tensor(value: torch.Tensor) -> list[Any]:
    """Convert Isaac tensors to stable JSON arrays."""
    return value.detach().cpu().tolist()


def _scenario_matches(
    expected: dict[str, torch.Tensor | float], actual: dict[str, torch.Tensor | float]
) -> bool:
    """Compare complete captured retry state with strict numeric tolerance."""
    if expected.keys() != actual.keys():
        return False
    for key in expected:
        left = expected[key]
        right = actual[key]
        if isinstance(left, torch.Tensor):
            if not isinstance(right, torch.Tensor):
                return False
            if left.dtype == torch.bool:
                if not torch.equal(left, right):
                    return False
            elif not torch.allclose(left, right, atol=1.0e-6, rtol=0.0):
                return False
        elif abs(float(left) - float(right)) > 1.0e-6:
            return False
    return True


def _capture_viewport_screenshot(
    env: AMR4WDNavigationEnv, requested_path: Path
) -> dict[str, object]:
    """Capture one bounded interactive viewport frame using Isaac Sim 5.1 API.

    Capture is optional because headless verification must not create an RTX
    viewport. The file check fails closed; no report can claim a screenshot
    merely because capture was requested.
    """

    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    if args.headless:
        raise ValueError("--viewport_screenshot requires an interactive non-headless launch")
    output = ROOT / requested_path
    if output.suffix.lower() != ".png":
        raise ValueError("--viewport_screenshot must use a .png filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)

    origins = env.scene.env_origins[:, :2]
    center = torch.mean(origins, dim=0).detach().cpu()
    span = float(
        torch.max(torch.max(origins, dim=0).values - torch.min(origins, dim=0).values)
        .detach()
        .cpu()
        .item()
    ) + 2.0 * env.cfg.arena_half_extent
    camera_height = max(8.0, span * 0.85)
    env.sim.set_camera_view(
        eye=(float(center[0]) + 0.65 * span, float(center[1]) + 0.65 * span, camera_height),
        target=(float(center[0]), float(center[1]), 0.0),
    )
    for _ in range(8):
        simulation_app.update()

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport available for requested screenshot")
    capture_handle = capture_viewport_to_file(viewport, file_path=str(output.resolve()))
    # Capture helper completes on Kit viewport frames. Keep its handle alive and
    # drive a bounded number of UI frames rather than waiting indefinitely.
    previous_size = -1
    stable_size_frames = 0
    for _ in range(240):
        simulation_app.update()
        if output.is_file():
            current_size = output.stat().st_size
            if current_size >= 100 and current_size == previous_size:
                stable_size_frames += 1
            else:
                stable_size_frames = 0
            previous_size = current_size
            if stable_size_frames >= 3:
                break
    del capture_handle
    if not output.is_file() or output.stat().st_size < 100:
        raise RuntimeError(f"Viewport screenshot capture did not produce a valid PNG: {output}")
    return {
        "requested": True,
        "captured": True,
        "path": str(output.resolve()),
        "bytes": output.stat().st_size,
        "sha256": _sha256(output),
        "camera_target_xy_m": [float(center[0]), float(center[1])],
        "camera_scene_span_m": span,
        "capture_api": "omni.kit.viewport.utility.capture_viewport_to_file",
    }


def _load_policy(
    env: AMR4WDNavigationEnv, checkpoint: Path, policy_steps: int
) -> dict[str, object]:
    """Load checkpoint actor and record deterministic finite inference proof.

    Uses the standalone exporter reconstruction instead of opening a second
    RSL-RL runner.  This avoids a duplicate Isaac Kit/Fabric context while the
    environment already proves the actual DirectRLEnv physics path.
    """
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if policy_steps < 1:
        raise ValueError("policy_steps must be at least 1")

    from scripts.export_isaac_lab_policy import build_actor_from_checkpoint

    policy = build_actor_from_checkpoint(checkpoint).to(env.device).eval()

    observations, _ = env.reset()
    observations = observations["policy"]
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
            next_observations, _, terminated, truncated, _ = env.step(policy_actions)
            observations = next_observations["policy"]
            done_count += int((terminated | truncated).sum().item())
    return {
        "requested": True,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "loader": "standalone actor reconstruction from RSL-RL actor_state_dict",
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
    if args.viewport_screenshot is not None and args.headless:
        raise ValueError("--viewport_screenshot requires an interactive non-headless launch")

    asset_path = Path(AMR4WD_USD_PATH)
    if not asset_path.is_file():
        raise FileNotFoundError(f"Direct task USD asset missing: {asset_path}")

    cfg = AMR4WDNavigationEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 20260716
    gym_environment = gym.make(AMR4WD_TASK_ID, cfg=cfg)
    env = gym_environment.unwrapped
    if not isinstance(env, AMR4WDNavigationEnv):
        raise RuntimeError(
            f"Gym task {AMR4WD_TASK_ID!r} resolved to unexpected type {type(env)!r}"
        )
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
        if tuple(detected_wheels) != AMR4WD_WHEEL_JOINTS:
            raise RuntimeError(f"Unexpected direct-task wheel joints: {detected_wheels}")

        start_xy = _local_xy(env).clone()
        commanded_action = torch.zeros((args.num_envs, cfg.action_space), device=env.device)
        commanded_action[:, 0] = 0.35
        commanded_action[:, 1] = 0.15
        rewards: list[float] = []
        done_events = 0
        peak_displacement_per_env = torch.zeros(args.num_envs, device=env.device)
        peak_wheel_velocity_per_env = torch.zeros(args.num_envs, device=env.device)
        finite_step_count = 0
        for _ in range(args.steps):
            observations, reward, terminated, truncated, _ = env.step(commanded_action)
            policy_step = observations["policy"]
            if tuple(policy_step.shape) != expected_observation_shape:
                raise RuntimeError(
                    f"Step observation shape mismatch: expected {expected_observation_shape}, "
                    f"got {tuple(policy_step.shape)}"
                )
            runtime_tensors = (
                policy_step,
                reward,
                terminated,
                truncated,
                env.robot.data.root_state_w,
                env.robot.data.joint_pos,
                env.robot.data.joint_vel,
                env._actions,
                env._wheel_velocity_targets,
            )
            if not all(bool(torch.isfinite(value).all().item()) for value in runtime_tensors):
                raise RuntimeError("Direct task produced non-finite runtime values")
            peak_displacement_per_env = torch.maximum(
                peak_displacement_per_env,
                torch.linalg.vector_norm(_local_xy(env) - start_xy, dim=-1),
            )
            peak_wheel_velocity_per_env = torch.maximum(
                peak_wheel_velocity_per_env,
                torch.abs(env.robot.data.joint_vel).amax(dim=-1),
            )
            finite_step_count += 1
            rewards.append(float(reward.mean().item()))
            done_events += int((terminated | truncated).sum().item())
        expected_vector_shape = (args.num_envs,)
        for name, tensor in (
            ("reward", reward),
            ("terminated", terminated),
            ("truncated", truncated),
        ):
            if tuple(tensor.shape) != expected_vector_shape:
                raise RuntimeError(
                    f"{name} shape mismatch: expected {expected_vector_shape}, got {tuple(tensor.shape)}"
                )
        final_xy = _local_xy(env)
        displacement = final_xy - start_xy
        max_displacement_m = float(peak_displacement_per_env.max().item())
        min_displacement_m = float(peak_displacement_per_env.min().item())
        if min_displacement_m <= 0.005:
            raise RuntimeError(
                "At least one environment produced no measurable physical root motion "
                f"(per-env peak displacement={_json_tensor(peak_displacement_per_env)})"
            )
        max_wheel_velocity_rad_s = float(peak_wheel_velocity_per_env.max().item())
        min_wheel_velocity_rad_s = float(peak_wheel_velocity_per_env.min().item())
        if min_wheel_velocity_rad_s <= 0.01:
            raise RuntimeError(
                "At least one environment produced no measurable wheel-joint velocity "
                f"(per-env peaks={_json_tensor(peak_wheel_velocity_per_env)})"
            )

        retry_scenario = env.capture_scenario(0)
        pre_reset_xy = _local_xy(env).clone()
        pre_reset_goals = env._goal_positions.clone()
        pre_reset_episode_lengths = env.episode_length_buf.clone()
        env.set_next_reset_scenario(0, retry_scenario)
        reset_observations, _ = env.reset()
        if tuple(reset_observations["policy"].shape) != expected_observation_shape:
            raise RuntimeError("Public retry reset returned unexpected observation shape")
        post_reset_xy = _local_xy(env).clone()
        post_reset_goals = env._goal_positions.clone()
        exact_scenario_restored = _scenario_matches(retry_scenario, env.capture_scenario(0))
        expected_start = torch.as_tensor(retry_scenario["start_xy"], device=env.device)
        reset_position_error = float(
            torch.linalg.vector_norm(post_reset_xy[0] - expected_start).item()
        )
        reset_state_cleared = all(
            bool(value)
            for value in (
                torch.allclose(
                    env.robot.data.root_lin_vel_w[0],
                    torch.zeros(3, device=env.device),
                    atol=1.0e-5,
                ),
                torch.allclose(
                    env.robot.data.root_ang_vel_w[0],
                    torch.zeros(3, device=env.device),
                    atol=1.0e-5,
                ),
                torch.allclose(
                    env.robot.data.joint_vel[0],
                    torch.zeros_like(env.robot.data.joint_vel[0]),
                    atol=1.0e-5,
                ),
                torch.allclose(
                    env._previous_actions[0], torch.zeros(2, device=env.device), atol=1.0e-6
                ),
                torch.allclose(
                    env._delayed_actions[0], torch.zeros(2, device=env.device), atol=1.0e-6
                ),
                int(env.episode_length_buf[0].item()) == 0,
            )
        )
        if args.num_envs > 1:
            other_position_change = float(
                torch.linalg.vector_norm(post_reset_xy[1:] - pre_reset_xy[1:], dim=-1).max().item()
            )
            other_goal_change = float(
                torch.linalg.vector_norm(post_reset_goals[1:] - pre_reset_goals[1:], dim=-1).max().item()
            )
            other_episode_length_change = int(
                torch.abs(env.episode_length_buf[1:] - pre_reset_episode_lengths[1:]).max().item()
            )
        else:
            other_position_change = 0.0
            other_goal_change = 0.0
            other_episode_length_change = 0
        independent_reset_passed = (
            exact_scenario_restored
            and reset_position_error <= 1.0e-5
            and reset_state_cleared
            and other_position_change <= 1.0e-5
            and other_goal_change <= 1.0e-5
            and other_episode_length_change == 0
        )
        if not independent_reset_passed:
            raise RuntimeError(
                "Public retry reset failed exact-state or environment-isolation check: "
                f"exact_scenario_restored={exact_scenario_restored}, "
                f"reset_position_error={reset_position_error:.8f}, "
                f"reset_state_cleared={reset_state_cleared}, "
                f"other_position_change={other_position_change:.8f}, "
                f"other_goal_change={other_goal_change:.8f}, "
                f"other_episode_length_change={other_episode_length_change}"
            )

        policy_proof: dict[str, object]
        if args.checkpoint is None:
            policy_proof = {"requested": False, "loaded": False}
        else:
            policy_proof = _load_policy(env, args.checkpoint, args.policy_steps)

        viewport_capture = (
            {"requested": False, "captured": False}
            if args.viewport_screenshot is None
            else _capture_viewport_screenshot(env, args.viewport_screenshot)
        )

        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": 1,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "verification_passed": True,
            "launch_mode": {
                "headless_requested": bool(args.headless),
                "interactive_viewer_requested": not bool(args.headless),
                "environment_render_mode": None,
                "render_interval_physics_steps": cfg.sim.render_interval,
            },
            "viewport_capture": viewport_capture,
            "task": {
                "gym_task_id": AMR4WD_TASK_ID,
                "gym_make_used": True,
                "gym_wrapper_class": (
                    f"{type(gym_environment).__module__}.{type(gym_environment).__qualname__}"
                ),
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
                "action_contract_version": ACTION_CONTRACT_VERSION,
                "asset_action_contract": "[normalized_linear_velocity, normalized_angular_velocity]",
            },
            "observation_probe": {
                "shape": list(policy_obs.shape),
                "dtype": str(policy_obs.dtype),
                "all_finite": True,
                "first_observation": _json_tensor(policy_obs[0]),
            },
            "parallel_environment_probe": {
                "observations_shape": list(policy_obs.shape),
                "actions_shape": list(commanded_action.shape),
                "rewards_shape": list(reward.shape),
                "terminated_shape": list(terminated.shape),
                "truncated_shape": list(truncated.shape),
                "finite_steps_checked": finite_step_count,
                "selectively_reset_environment": 0,
                "public_retry_reset_api_used": True,
                "exact_scenario_restored": exact_scenario_restored,
                "reset_position_error_m": reset_position_error,
                "reset_state_cleared": reset_state_cleared,
                "max_other_environment_position_change_m": other_position_change,
                "max_other_environment_goal_change_m": other_goal_change,
                "max_other_environment_episode_length_change": other_episode_length_change,
                "independent_reset_passed": independent_reset_passed,
            },
            "action_physics_probe": {
                "requested_normalized_action": _json_tensor(commanded_action[0]),
                "nominal_body_twist_v_mps_omega_radps": normalized_action_to_body_twist(
                    _json_tensor(commanded_action[0])
                ).tolist(),
                "nominal_wheel_velocity_targets_rad_s": normalized_action_to_four_wheel_velocities_rad_s(
                    _json_tensor(commanded_action[0])
                ).tolist(),
                "steps": args.steps,
                "post_lag_action_first_environment": _json_tensor(env._actions[0]),
                "post_randomization_wheel_velocity_targets_first_environment_rad_s": _json_tensor(
                    env._wheel_velocity_targets[0]
                ),
                "motor_strength_first_environment": _json_tensor(env._motor_strength[0]),
                "start_xy_m": _json_tensor(start_xy),
                "final_xy_m": _json_tensor(final_xy),
                "displacement_xy_m": _json_tensor(displacement),
                "max_displacement_m": max_displacement_m,
                "min_peak_displacement_m": min_displacement_m,
                "peak_displacement_per_environment_m": _json_tensor(peak_displacement_per_env),
                "max_wheel_velocity_rad_s": max_wheel_velocity_rad_s,
                "min_peak_wheel_velocity_rad_s": min_wheel_velocity_rad_s,
                "peak_wheel_velocity_per_environment_rad_s": _json_tensor(
                    peak_wheel_velocity_per_env
                ),
                "mean_rewards": rewards,
                "done_events": done_events,
            },
            "policy_load_probe": policy_proof,
        }
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"DIRECT_TASK_VERIFICATION_PASS={output}")
    finally:
        gym_environment.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        error_path = ROOT / "reports" / "amr4wd_direct_task_verification_error.txt"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close(wait_for_replicator=False)
