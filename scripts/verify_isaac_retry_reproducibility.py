r"""Verify forced failure, exact retry, independent reset, and fixed-seed behavior.

Run through Isaac Lab, never plain system Python::

    D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_retry_reproducibility.py \
      --headless --num_envs 4 --max_retries_per_test 3

The verifier intentionally sends a non-finite action only to environment zero.
The AMR task must sanitize it before PhysX, classify it as ``invalid_state``, and
terminate that environment.  Each bounded retry restores one captured scenario
through the public retry API.  No policy checkpoint is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=20260716)
parser.add_argument("--max_retries_per_test", type=int, default=3)
parser.add_argument("--tolerance", type=float, default=1.0e-6)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("artifacts/verification/forced_retry_reproducibility.json"),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

from src.isaac_lab.deployment_contract import ACTION_CONTRACT_VERSION  # noqa: E402
from src.isaac_lab.direct_goal_env import (  # noqa: E402
    AMR4WDNavigationEnv,
    AMR4WDNavigationEnvCfg,
)


def _json_value(value: Any) -> Any:
    """Convert scenario/tensor values to deterministic JSON data."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    return value


def _scenario_fingerprint(scenario: dict[str, torch.Tensor | float]) -> str:
    encoded = json.dumps(_json_value(scenario), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _tensor_close(left: torch.Tensor, right: torch.Tensor, tolerance: float) -> bool:
    if left.dtype == torch.bool or right.dtype == torch.bool:
        return bool(torch.equal(left.detach().cpu(), right.detach().cpu()))
    return bool(
        torch.allclose(
            left.detach().cpu(), right.detach().cpu(), atol=tolerance, rtol=0.0, equal_nan=True
        )
    )


def _scenarios_equal(
    left: dict[str, torch.Tensor | float],
    right: dict[str, torch.Tensor | float],
    tolerance: float,
) -> bool:
    """Compare complete captured retry contracts, including randomization."""
    if set(left) != set(right):
        return False
    for key in left:
        left_value, right_value = left[key], right[key]
        if isinstance(left_value, torch.Tensor) and isinstance(right_value, torch.Tensor):
            if not _tensor_close(left_value, right_value, tolerance):
                return False
        elif not math.isclose(
            float(left_value), float(right_value), rel_tol=0.0, abs_tol=tolerance
        ):
            return False
    return True


def _physical_snapshot(env: AMR4WDNavigationEnv, env_id: int) -> dict[str, torch.Tensor]:
    """Capture physical/task state that a selective reset must not modify."""
    return {
        "root_pos": env.robot.data.root_pos_w[env_id].detach().clone(),
        "root_quat": env.robot.data.root_quat_w[env_id].detach().clone(),
        "root_lin_vel": env.robot.data.root_lin_vel_b[env_id].detach().clone(),
        "root_ang_vel": env.robot.data.root_ang_vel_b[env_id].detach().clone(),
        "joint_pos": env.robot.data.joint_pos[env_id].detach().clone(),
        "joint_vel": env.robot.data.joint_vel[env_id].detach().clone(),
        "goal": env._goal_positions[env_id].detach().clone(),
        "previous_actions": env._previous_actions[env_id].detach().clone(),
        "delayed_actions": env._delayed_actions[env_id].detach().clone(),
        "episode_length": env.episode_length_buf[env_id].detach().clone(),
    }


def _snapshot_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor], tolerance: float
) -> tuple[bool, dict[str, float]]:
    max_changes: dict[str, float] = {}
    for key in left:
        left_value = left[key].detach().cpu()
        right_value = right[key].detach().cpu()
        if left_value.dtype == torch.bool:
            max_changes[key] = 0.0 if torch.equal(left_value, right_value) else 1.0
        else:
            max_changes[key] = float(torch.max(torch.abs(left_value - right_value)).item())
    return all(change <= tolerance for change in max_changes.values()), max_changes


def _cleared_state(env: AMR4WDNavigationEnv, env_id: int, tolerance: float) -> dict[str, object]:
    """Return every retry-reset invariant and combined result."""
    zero_checks = {
        "episode_length_zero": int(env.episode_length_buf[env_id].item()) == 0,
        "root_linear_velocity_zero": bool(
            torch.all(torch.abs(env.robot.data.root_lin_vel_b[env_id]) <= tolerance).item()
        ),
        "root_angular_velocity_zero": bool(
            torch.all(torch.abs(env.robot.data.root_ang_vel_b[env_id]) <= tolerance).item()
        ),
        "joint_velocity_zero": bool(
            torch.all(torch.abs(env.robot.data.joint_vel[env_id]) <= tolerance).item()
        ),
        "previous_actions_zero": bool(
            torch.all(torch.abs(env._previous_actions[env_id]) <= tolerance).item()
        ),
        "delayed_actions_zero": bool(
            torch.all(torch.abs(env._delayed_actions[env_id]) <= tolerance).item()
        ),
        "action_history_zero": bool(
            torch.all(torch.abs(env.actions[env_id]) <= tolerance).item()
        ),
        "invalid_action_cleared": not bool(env._invalid_action[env_id].item()),
        "path_length_zero": abs(float(env._episode_path_lengths[env_id].item())) <= tolerance,
        "reset_terminated_cleared": not bool(env.reset_terminated[env_id].item()),
        "reset_timeout_cleared": not bool(env.reset_time_outs[env_id].item()),
        "reset_buffer_cleared": not bool(env.reset_buf[env_id].item()),
        "completed_success_cleared": not bool(env.completed_success[env_id].item()),
        "completed_invalid_state_cleared": not bool(
            env.completed_invalid_state[env_id].item()
        ),
        "completed_failure_reason_cleared": (
            int(env.completed_failure_reason[env_id].item()) == env.FAILURE_NONE
        ),
    }
    return {**zero_checks, "all_cleared": all(zero_checks.values())}


def main() -> None:
    """Execute bounded forced retries and fail on any broken invariant."""
    if args.num_envs < 2:
        raise ValueError("--num_envs must be at least 2 to prove unrelated environment isolation")
    if args.max_retries_per_test < 0:
        raise ValueError("--max_retries_per_test cannot be negative")
    if args.tolerance <= 0.0:
        raise ValueError("--tolerance must be positive")

    cfg = AMR4WDNavigationEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = AMR4WDNavigationEnv(cfg=cfg)
    try:
        # Re-seeding a full reset twice must reproduce complete scenario state.
        torch.manual_seed(args.seed)
        env.reset(seed=args.seed)
        first_seeded = env.capture_scenario(0)
        torch.manual_seed(args.seed)
        env.reset(seed=args.seed)
        second_seeded = env.capture_scenario(0)
        fixed_seed_reproducible = _scenarios_equal(first_seeded, second_seeded, args.tolerance)
        if not fixed_seed_reproducible:
            raise RuntimeError("Fixed seed did not reproduce complete environment-zero scenario")

        original = second_seeded
        original_fingerprint = _scenario_fingerprint(original)
        attempts: list[dict[str, object]] = []
        allowed_attempts = args.max_retries_per_test + 1

        for attempt_number in range(1, allowed_attempts + 1):
            unrelated_before = _physical_snapshot(env, 1)
            unrelated_scenario_before = env.capture_scenario(1)

            env.set_next_reset_scenario(0, original)
            env.reset()

            restored = env.capture_scenario(0)
            unrelated_after = _physical_snapshot(env, 1)
            unrelated_scenario_after = env.capture_scenario(1)
            unrelated_physical_unchanged, unrelated_max_changes = _snapshot_equal(
                unrelated_before, unrelated_after, args.tolerance
            )
            unrelated_scenario_unchanged = _scenarios_equal(
                unrelated_scenario_before, unrelated_scenario_after, args.tolerance
            )
            exact_scenario_restored = _scenarios_equal(original, restored, args.tolerance)
            state_clearance = _cleared_state(env, 0, args.tolerance)
            if not exact_scenario_restored:
                raise RuntimeError(f"Attempt {attempt_number}: exact scenario restore failed")
            if not bool(state_clearance["all_cleared"]):
                raise RuntimeError(f"Attempt {attempt_number}: retry state was not fully cleared")
            if not unrelated_physical_unchanged or not unrelated_scenario_unchanged:
                raise RuntimeError(
                    f"Attempt {attempt_number}: environment-zero reset changed environment one"
                )

            actions = torch.zeros((args.num_envs, cfg.action_space), device=env.device)
            actions[0, 0] = float("nan")
            _, rewards, terminated, truncated, _ = env.step(actions)
            forced_invalid_failure = (
                bool(terminated[0].item())
                and not bool(truncated[0].item())
                and bool(env.completed_invalid_state[0].item())
                and int(env.completed_failure_reason[0].item()) == env.FAILURE_INVALID_STATE
                and bool(torch.isfinite(rewards).all().item())
            )
            unrelated_not_terminated = not bool(
                (terminated[1] | truncated[1]).item()
            )
            if not forced_invalid_failure:
                raise RuntimeError(
                    f"Attempt {attempt_number}: NaN action was not safely classified as invalid_state"
                )
            if not unrelated_not_terminated:
                raise RuntimeError(
                    f"Attempt {attempt_number}: forced environment-zero failure ended environment one"
                )

            attempts.append(
                {
                    "attempt": attempt_number,
                    "retry": attempt_number - 1,
                    "scenario_fingerprint_before_failure": _scenario_fingerprint(restored),
                    "exact_scenario_restored": exact_scenario_restored,
                    "state_clearance": state_clearance,
                    "unrelated_environment_physical_unchanged": unrelated_physical_unchanged,
                    "unrelated_environment_scenario_unchanged": unrelated_scenario_unchanged,
                    "unrelated_environment_max_changes": unrelated_max_changes,
                    "forced_action": ["NaN", 0.0],
                    "forced_failure_reason": env.FAILURE_REASON_NAMES[env.FAILURE_INVALID_STATE],
                    "terminated": bool(terminated[0].item()),
                    "truncated": bool(truncated[0].item()),
                    "finite_reward_vector": bool(torch.isfinite(rewards).all().item()),
                    "unrelated_environment_not_terminated": unrelated_not_terminated,
                }
            )

        retry_limit_enforced = len(attempts) == allowed_attempts
        all_fingerprints_match = all(
            record["scenario_fingerprint_before_failure"] == original_fingerprint
            for record in attempts
        )
        verification_passed = (
            fixed_seed_reproducible and retry_limit_enforced and all_fingerprints_match
        )
        if not verification_passed:
            raise RuntimeError("Forced retry/reproducibility acceptance failed")

        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": 1,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "verification_passed": verification_passed,
            "seed": args.seed,
            "num_envs": args.num_envs,
            "max_retries_per_test": args.max_retries_per_test,
            "maximum_attempts": allowed_attempts,
            "attempt_count": len(attempts),
            "retry_limit_enforced": retry_limit_enforced,
            "fixed_seed_reproducible": fixed_seed_reproducible,
            "original_scenario_fingerprint": original_fingerprint,
            "all_retry_scenario_fingerprints_match": all_fingerprints_match,
            "original_scenario": _json_value(original),
            "attempts": attempts,
        }
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"FORCED_RETRY_REPRODUCIBILITY_PASS={output}")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        failure_trace = traceback.format_exc()
        output_path = ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "action_contract_version": ACTION_CONTRACT_VERSION,
                    "verified_at_utc": datetime.now(UTC).isoformat(),
                    "verification_passed": False,
                    "seed": args.seed,
                    "num_envs": args.num_envs,
                    "max_retries_per_test": args.max_retries_per_test,
                    "error": failure_trace,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        error_path = ROOT / "reports" / "forced_retry_reproducibility_error.txt"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(failure_trace, encoding="utf-8")
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
