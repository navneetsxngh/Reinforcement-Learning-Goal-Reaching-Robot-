"""Pure NumPy AMR4WD policy contract shared by training and deployment.

Policy outputs normalized body-twist commands.  Wheel velocity targets are a
deterministic deployment detail, not learned wheel-effort commands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


ACTION_CONTRACT_VERSION = "amr4wd_body_twist_v1"
POLICY_CONTRACT_SIDECAR_FILENAME = "policy_contract.json"
EXPORTED_POLICY_METADATA_FILENAME = "amr4wd_navigation_policy_metadata.json"


@dataclass(frozen=True)
class AMR4WDPolicyContract:
    """Exact dimensions, limits, geometry, and timing for PPO inference."""

    action_contract_version: str = ACTION_CONTRACT_VERSION
    arena_half_extent_m: float = 4.0
    linear_velocity_limit_mps: float = 1.2
    angular_velocity_limit_radps: float = 2.5
    wheel_radius_m: float = 0.13
    wheel_track_m: float = 0.47
    wheel_target_limit_radps: float = 14.0
    wheel_solver_velocity_limit_radps: float = 28.0
    wheel_effort_limit_nm: float = 18.0
    control_dt_s: float = 0.05
    wheel_direction_signs: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    wheel_direction_remote_verification_required: bool = True
    range_sensor_max_m: float = 4.0
    range_count: int = 8
    observation_dim: int = 13
    action_dim: int = 2

    def __post_init__(self) -> None:
        positive = (
            self.arena_half_extent_m,
            self.linear_velocity_limit_mps,
            self.angular_velocity_limit_radps,
            self.wheel_radius_m,
            self.wheel_track_m,
            self.wheel_target_limit_radps,
            self.wheel_solver_velocity_limit_radps,
            self.wheel_effort_limit_nm,
            self.control_dt_s,
            self.range_sensor_max_m,
        )
        if any(value <= 0.0 for value in positive):
            raise ValueError("all physical limits must be positive")
        if self.action_contract_version != ACTION_CONTRACT_VERSION:
            raise ValueError(
                f"action_contract_version must be {ACTION_CONTRACT_VERSION!r}"
            )
        if self.observation_dim != 5 + self.range_count:
            raise ValueError("observation_dim must equal five navigation values plus ranges")
        if self.action_dim != 2:
            raise ValueError("body-twist action_dim must equal two")
        if self.wheel_target_limit_radps > self.wheel_solver_velocity_limit_radps:
            raise ValueError("wheel target limit cannot exceed solver velocity limit")
        if len(self.wheel_direction_signs) != 4 or any(
            sign not in (-1.0, 1.0) for sign in self.wheel_direction_signs
        ):
            raise ValueError("wheel_direction_signs must contain four values, each -1 or +1")


DEFAULT_AMR4WD_POLICY_CONTRACT = AMR4WDPolicyContract()


def wrap_to_pi(angle_rad: float) -> float:
    """Return angle in ``[-pi, pi]``."""
    return float(np.arctan2(np.sin(angle_rad), np.cos(angle_rad)))


def build_amr4wd_navigation_observation(
    pose_xy_yaw: Sequence[float] | np.ndarray,
    goal_xy: Sequence[float] | np.ndarray,
    linear_velocity_mps: float,
    angular_velocity_radps: float,
    normalized_ranges: Sequence[float] | np.ndarray,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> np.ndarray:
    """Build exact 13-value observation used by Isaac Lab and edge inference."""
    pose = np.asarray(pose_xy_yaw, dtype=np.float64).ravel()
    goal = np.asarray(goal_xy, dtype=np.float64).ravel()
    ranges = np.asarray(normalized_ranges, dtype=np.float64).ravel()
    if pose.size < 3 or goal.size < 2:
        raise ValueError("pose must contain x/y/yaw and goal must contain x/y")
    if ranges.size != contract.range_count:
        raise ValueError(f"expected {contract.range_count} normalized ranges, received {ranges.size}")
    dx, dy = float(goal[0] - pose[0]), float(goal[1] - pose[1])
    distance = float(np.hypot(dx, dy))
    bearing = wrap_to_pi(float(np.arctan2(dy, dx) - pose[2]))
    observation = np.concatenate(
        (
            np.array(
                [
                    distance / (2.0 * contract.arena_half_extent_m),
                    np.sin(bearing),
                    np.cos(bearing),
                    float(linear_velocity_mps) / contract.linear_velocity_limit_mps,
                    float(angular_velocity_radps) / contract.angular_velocity_limit_radps,
                ],
                dtype=np.float32,
            ),
            np.clip(ranges, 0.0, 1.0).astype(np.float32),
        )
    )
    return np.clip(observation, -1.5, 1.5).astype(np.float32)


def normalized_action_to_body_twist(
    normalized_action: Sequence[float] | np.ndarray,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> np.ndarray:
    """Clip normalized ``[linear, angular]`` action and scale to SI body twist."""
    action = np.asarray(normalized_action, dtype=np.float64).ravel()
    if action.size != contract.action_dim:
        raise ValueError(f"expected {contract.action_dim} actions, received {action.size}")
    action = np.clip(action, -1.0, 1.0)
    return np.array(
        [
            action[0] * contract.linear_velocity_limit_mps,
            action[1] * contract.angular_velocity_limit_radps,
        ],
        dtype=np.float32,
    )


def body_twist_to_four_wheel_velocities_rad_s(
    body_twist: Sequence[float] | np.ndarray,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> np.ndarray:
    """Convert bounded ``[v, omega]`` to signed FL, FR, RL, RR targets."""
    twist = np.asarray(body_twist, dtype=np.float64).ravel()
    if twist.size != contract.action_dim:
        raise ValueError(f"expected {contract.action_dim} body-twist values, received {twist.size}")
    linear = float(
        np.clip(
            twist[0],
            -contract.linear_velocity_limit_mps,
            contract.linear_velocity_limit_mps,
        )
    )
    angular = float(
        np.clip(
            twist[1],
            -contract.angular_velocity_limit_radps,
            contract.angular_velocity_limit_radps,
        )
    )
    half_track = 0.5 * contract.wheel_track_m
    left = (linear - angular * half_track) / contract.wheel_radius_m
    right = (linear + angular * half_track) / contract.wheel_radius_m
    wheel_targets = np.array([left, right, left, right], dtype=np.float64)
    wheel_targets *= np.asarray(contract.wheel_direction_signs, dtype=np.float64)
    return np.clip(
        wheel_targets,
        -contract.wheel_target_limit_radps,
        contract.wheel_target_limit_radps,
    ).astype(np.float32)


def normalized_action_to_four_wheel_velocities_rad_s(
    normalized_action: Sequence[float] | np.ndarray,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> np.ndarray:
    """Map normalized body-twist action to signed FL, FR, RL, RR targets."""
    return body_twist_to_four_wheel_velocities_rad_s(
        normalized_action_to_body_twist(normalized_action, contract),
        contract,
    )


def deployment_metadata(
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> dict[str, object]:
    """Return JSON-safe TorchScript and deployment interface metadata."""
    return {
        "action_contract_version": contract.action_contract_version,
        "robot": "AMR4WD research platform",
        "policy_input": [
            "goal distance / (2 * arena_half_extent_m)",
            "sin(goal bearing in robot frame)",
            "cos(goal bearing in robot frame)",
            "body forward velocity / linear_velocity_limit_mps",
            "body yaw rate / angular_velocity_limit_radps",
            "8 normalized obstacle ranges: front counter-clockwise at 45 degree increments",
        ],
        "policy_output": ["normalized_linear_velocity", "normalized_angular_velocity"],
        "policy_output_is_twist": True,
        "body_twist_scales": {
            "linear_velocity_mps": contract.linear_velocity_limit_mps,
            "angular_velocity_radps": contract.angular_velocity_limit_radps,
        },
        "wheel_order": ["front_left", "front_right", "rear_left", "rear_right"],
        "wheel_velocity_mapping": (
            "left=(v-omega*wheel_track_m/2)/wheel_radius_m; "
            "right=(v+omega*wheel_track_m/2)/wheel_radius_m"
        ),
        "wheel_radius_m": contract.wheel_radius_m,
        "wheel_track_m": contract.wheel_track_m,
        "wheel_target_limit_radps": contract.wheel_target_limit_radps,
        "wheel_solver_velocity_limit_radps": contract.wheel_solver_velocity_limit_radps,
        "wheel_effort_limit_nm": contract.wheel_effort_limit_nm,
        "wheel_direction_signs": list(contract.wheel_direction_signs),
        "wheel_direction_remote_verification_required": (
            contract.wheel_direction_remote_verification_required
        ),
        "control_dt_s": contract.control_dt_s,
        "observation_dim": contract.observation_dim,
        "action_dim": contract.action_dim,
        "safety_requirement": (
            "Verify wheel directions on remote Isaac runtime; require velocity/effort limits, "
            "stale-sensor watchdog, and hardware e-stop."
        ),
    }


def write_policy_contract_sidecar(
    output_directory: str | Path,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> Path:
    """Write deterministic contract metadata beside training checkpoints."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    sidecar_path = directory / POLICY_CONTRACT_SIDECAR_FILENAME
    sidecar_path.write_text(
        json.dumps(deployment_metadata(contract), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return sidecar_path


def validate_checkpoint_policy_contract(
    checkpoint_path: str | Path,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> dict[str, object]:
    """Load sibling sidecar and reject absent or incompatible checkpoints."""
    checkpoint = Path(checkpoint_path)
    sidecar_path = checkpoint.parent / POLICY_CONTRACT_SIDECAR_FILENAME
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"checkpoint policy contract missing: {sidecar_path}; reject checkpoint"
        )
    try:
        metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"invalid checkpoint policy contract: {sidecar_path}") from exc
    actual_version = metadata.get("action_contract_version")
    if actual_version != contract.action_contract_version:
        raise ValueError(
            "checkpoint action contract mismatch: "
            f"expected {contract.action_contract_version!r}, received {actual_version!r}"
        )
    expected_dimensions = (contract.observation_dim, contract.action_dim)
    actual_dimensions = (metadata.get("observation_dim"), metadata.get("action_dim"))
    if actual_dimensions != expected_dimensions:
        raise ValueError(
            "checkpoint policy dimensions mismatch: "
            f"expected {expected_dimensions}, received {actual_dimensions}"
        )
    return metadata


def validate_exported_policy_metadata(
    model_path: str | Path,
    contract: AMR4WDPolicyContract = DEFAULT_AMR4WD_POLICY_CONTRACT,
) -> dict[str, object]:
    """Reject an exported actor without matching body-twist metadata."""
    model = Path(model_path)
    metadata_path = model.parent / EXPORTED_POLICY_METADATA_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"exported policy metadata missing: {metadata_path}; reject model"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"invalid exported policy metadata: {metadata_path}") from exc
    if metadata.get("action_contract_version") != contract.action_contract_version:
        raise ValueError("exported policy action contract mismatch")
    if metadata.get("policy_output_is_twist") is not True:
        raise ValueError("exported policy output is not declared as body twist")
    dimensions = (metadata.get("observation_dim"), metadata.get("action_dim"))
    if dimensions != (contract.observation_dim, contract.action_dim):
        raise ValueError(
            "exported policy dimensions mismatch: "
            f"expected {(contract.observation_dim, contract.action_dim)}, received {dimensions}"
        )
    return metadata
