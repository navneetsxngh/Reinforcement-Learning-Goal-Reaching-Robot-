"""Pure-Python deployment contract for the verified Isaac Lab PPO policy.

This file intentionally imports neither Isaac Lab nor ROS 2.  It is the one
place that defines the observation and action meanings used by the final RSL-RL
checkpoint.  Keeping it importable on a robot computer makes parity tests
possible before any motor is enabled.

Important: the trained Isaac action is normalized *wheel effort*, represented as
``[forward_effort, turn_effort]``.  It is not a ``geometry_msgs/Twist`` command.
An installed robot needs a calibrated low-level effort controller before it can
receive this policy's output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class IsaacGoalPolicyContract:
    """Units, limits, and input/output order for the Isaac RSL-RL policy."""

    arena_half_extent_m: float = 2.4
    linear_velocity_limit_mps: float = 0.65
    angular_velocity_limit_radps: float = 2.2
    wheel_effort_forward_nm: float = 0.30
    wheel_effort_turn_nm: float = 0.15
    observation_dim: int = 5
    action_dim: int = 2

    def __post_init__(self) -> None:
        if self.arena_half_extent_m <= 0.0:
            raise ValueError("arena_half_extent_m must be positive")
        if self.linear_velocity_limit_mps <= 0.0 or self.angular_velocity_limit_radps <= 0.0:
            raise ValueError("velocity limits must be positive")
        if self.wheel_effort_forward_nm <= 0.0 or self.wheel_effort_turn_nm <= 0.0:
            raise ValueError("wheel effort scales must be positive")


DEFAULT_ISAAC_GOAL_POLICY_CONTRACT = IsaacGoalPolicyContract()


def wrap_to_pi(angle_rad: float) -> float:
    """Return angle in [-pi, pi], matching ``DiffDriveGoalEnv``."""
    return float(np.arctan2(np.sin(angle_rad), np.cos(angle_rad)))


def build_isaac_goal_observation(
    pose_xy_yaw: Sequence[float] | np.ndarray,
    goal_xy: Sequence[float] | np.ndarray,
    linear_velocity_mps: float,
    angular_velocity_radps: float,
    contract: IsaacGoalPolicyContract = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT,
) -> np.ndarray:
    """Build exact deterministic inference observation for the Isaac policy.

    Training added noise and a persistent bias.  Deployment and parity checks
    deliberately omit both; real sensor noise belongs in measured calibration.
    """
    pose = np.asarray(pose_xy_yaw, dtype=np.float64).ravel()
    goal = np.asarray(goal_xy, dtype=np.float64).ravel()
    if pose.size < 3:
        raise ValueError("pose_xy_yaw must contain x, y, yaw")
    if goal.size < 2:
        raise ValueError("goal_xy must contain x, y")
    dx, dy = float(goal[0] - pose[0]), float(goal[1] - pose[1])
    distance = float(np.hypot(dx, dy))
    bearing = wrap_to_pi(float(np.arctan2(dy, dx) - pose[2]))
    observation = np.array(
        [
            distance / (2.0 * contract.arena_half_extent_m),
            bearing / np.pi,
            bearing / np.pi,
            float(linear_velocity_mps) / contract.linear_velocity_limit_mps,
            float(angular_velocity_radps) / contract.angular_velocity_limit_radps,
        ],
        dtype=np.float32,
    )
    return np.clip(observation, -1.5, 1.5)


def normalized_action_to_wheel_efforts_nm(
    normalized_action: Sequence[float] | np.ndarray,
    contract: IsaacGoalPolicyContract = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT,
) -> np.ndarray:
    """Convert policy action to `[left_effort_nm, right_effort_nm]`.

    This matches ``DiffDriveGoalEnv._apply_action`` after action clipping.  It
    must be connected only to a calibrated effort-capable motor controller.
    """
    action = np.asarray(normalized_action, dtype=np.float64).ravel()
    if action.size != contract.action_dim:
        raise ValueError(f"expected {contract.action_dim} actions, received {action.size}")
    forward_effort = float(np.clip(action[0], -1.0, 1.0)) * contract.wheel_effort_forward_nm
    turn_effort = float(np.clip(action[1], -1.0, 1.0)) * contract.wheel_effort_turn_nm
    return np.array(
        [forward_effort - turn_effort, forward_effort + turn_effort], dtype=np.float32
    )


def deployment_metadata(contract: IsaacGoalPolicyContract = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT) -> dict[str, object]:
    """Return JSON-safe model interface metadata for deployment artifacts."""
    return {
        "policy_input": [
            "distance / (2 * arena_half_extent_m)",
            "goal bearing in robot frame / pi",
            "goal heading error / pi (same value in this task)",
            "body linear velocity / linear_velocity_limit_mps",
            "body angular velocity / angular_velocity_limit_radps",
        ],
        "policy_output": ["normalized_forward_effort", "normalized_turn_effort"],
        "policy_output_is_twist": False,
        "wheel_effort_mapping": "left=0.30*a0-0.15*a1; right=0.30*a0+0.15*a1",
        "contract": {
            "arena_half_extent_m": contract.arena_half_extent_m,
            "linear_velocity_limit_mps": contract.linear_velocity_limit_mps,
            "angular_velocity_limit_radps": contract.angular_velocity_limit_radps,
            "wheel_effort_forward_nm": contract.wheel_effort_forward_nm,
            "wheel_effort_turn_nm": contract.wheel_effort_turn_nm,
        },
        "safety_requirement": "Use only after calibration and independent e-stop/watchdog verification.",
    }
