"""No-Isaac-runtime tests for AMR4WD policy input/output semantics."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    EXPORTED_POLICY_METADATA_FILENAME,
    POLICY_CONTRACT_SIDECAR_FILENAME,
    AMR4WDPolicyContract,
    DEFAULT_AMR4WD_POLICY_CONTRACT,
    body_twist_to_four_wheel_velocities_rad_s,
    build_amr4wd_navigation_observation,
    deployment_metadata,
    normalized_action_to_body_twist,
    normalized_action_to_four_wheel_velocities_rad_s,
    validate_checkpoint_policy_contract,
    validate_exported_policy_metadata,
    write_policy_contract_sidecar,
)


def test_observation_has_goal_motion_and_eight_ranges() -> None:
    observation = build_amr4wd_navigation_observation(
        [0.0, 0.0, 0.0], [4.0, 0.0], 0.6, 1.25, np.linspace(0.0, 1.0, 8)
    )
    assert observation.shape == (13,)
    assert observation.dtype == np.float32
    assert np.allclose(observation[:5], [0.5, 0.0, 1.0, 0.5, 0.5])


def test_bearing_uses_continuous_sine_cosine() -> None:
    observation = build_amr4wd_navigation_observation(
        [0.0, 0.0, np.pi - 0.01], [1.0, 0.0], 0.0, 0.0, np.ones(8)
    )
    assert observation[1] == pytest.approx(np.sin(-np.pi + 0.01), abs=1e-6)
    assert observation[2] == pytest.approx(np.cos(-np.pi + 0.01), abs=1e-6)


def test_normalized_action_clips_and_scales_to_body_twist() -> None:
    twist = normalized_action_to_body_twist([10.0, -10.0])
    assert twist.dtype == np.float32
    assert np.allclose(twist, [1.2, -2.5])


def test_body_twist_maps_to_four_skid_steer_wheels() -> None:
    velocities = body_twist_to_four_wheel_velocities_rad_s([1.2, 2.5])
    assert velocities.dtype == np.float32
    assert np.allclose(velocities, [4.7115383, 13.75, 4.7115383, 13.75])


def test_normalized_action_maps_to_four_wheel_velocities() -> None:
    velocities = normalized_action_to_four_wheel_velocities_rad_s([1.0, 1.0])
    assert np.allclose(velocities, [4.7115383, 13.75, 4.7115383, 13.75])


def test_wheel_targets_clamp_independently_of_solver_limit() -> None:
    contract = AMR4WDPolicyContract(
        wheel_radius_m=0.01,
        wheel_target_limit_radps=14.0,
        wheel_solver_velocity_limit_radps=28.0,
    )
    velocities = normalized_action_to_four_wheel_velocities_rad_s([0.0, 1.0], contract)
    assert np.allclose(velocities, [-14.0, 14.0, -14.0, 14.0])


def test_wheel_direction_signs_are_explicit_and_applied() -> None:
    contract = AMR4WDPolicyContract(wheel_direction_signs=(-1.0, 1.0, -1.0, 1.0))
    velocities = normalized_action_to_four_wheel_velocities_rad_s([1.0, 0.0], contract)
    assert np.allclose(velocities, [-9.230769, 9.230769, -9.230769, 9.230769])
    assert contract.wheel_direction_remote_verification_required is True


def test_contract_rejects_invalid_limits_and_signs() -> None:
    with pytest.raises(ValueError, match="target limit"):
        AMR4WDPolicyContract(
            wheel_target_limit_radps=29.0,
            wheel_solver_velocity_limit_radps=28.0,
        )
    with pytest.raises(ValueError, match="wheel_direction_signs"):
        AMR4WDPolicyContract(wheel_direction_signs=(1.0, 1.0, 0.0, 1.0))


def test_metadata_is_versioned_torchscript_contract() -> None:
    metadata = deployment_metadata(DEFAULT_AMR4WD_POLICY_CONTRACT)
    assert metadata["action_contract_version"] == ACTION_CONTRACT_VERSION
    assert metadata["robot"] == "AMR4WD research platform"
    assert metadata["observation_dim"] == 13
    assert metadata["action_dim"] == 2
    assert metadata["policy_output_is_twist"] is True
    assert metadata["wheel_direction_signs"] == [1.0, 1.0, 1.0, 1.0]
    assert metadata["wheel_direction_remote_verification_required"] is True
    assert metadata["wheel_target_limit_radps"] == 14.0
    assert metadata["wheel_solver_velocity_limit_radps"] == 28.0
    assert metadata["wheel_effort_limit_nm"] == 18.0
    assert metadata["control_dt_s"] == 0.05
    json.dumps(metadata)


def test_checkpoint_sidecar_round_trip(tmp_path) -> None:
    checkpoint = tmp_path / "model_100.pt"
    checkpoint.touch()
    sidecar = write_policy_contract_sidecar(tmp_path)
    assert sidecar == tmp_path / POLICY_CONTRACT_SIDECAR_FILENAME
    metadata = validate_checkpoint_policy_contract(checkpoint)
    assert metadata["action_contract_version"] == ACTION_CONTRACT_VERSION


def test_checkpoint_without_sidecar_is_rejected(tmp_path) -> None:
    checkpoint = tmp_path / "old_effort_policy.pt"
    checkpoint.touch()
    with pytest.raises(FileNotFoundError, match="reject checkpoint"):
        validate_checkpoint_policy_contract(checkpoint)


def test_checkpoint_with_mismatched_contract_is_rejected(tmp_path) -> None:
    checkpoint = tmp_path / "old_effort_policy.pt"
    checkpoint.touch()
    (tmp_path / POLICY_CONTRACT_SIDECAR_FILENAME).write_text(
        json.dumps(
            {
                "action_contract_version": "amr4wd_wheel_effort_v0",
                "observation_dim": 13,
                "action_dim": 2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="action contract mismatch"):
        validate_checkpoint_policy_contract(checkpoint)


def test_exported_policy_metadata_round_trip(tmp_path) -> None:
    model = tmp_path / "amr4wd_navigation_policy.pt"
    model.touch()
    (tmp_path / EXPORTED_POLICY_METADATA_FILENAME).write_text(
        json.dumps(deployment_metadata()), encoding="utf-8"
    )
    metadata = validate_exported_policy_metadata(model)
    assert metadata["action_contract_version"] == ACTION_CONTRACT_VERSION


def test_exported_policy_without_metadata_is_rejected(tmp_path) -> None:
    model = tmp_path / "legacy_effort_policy.pt"
    model.touch()
    with pytest.raises(FileNotFoundError, match="reject model"):
        validate_exported_policy_metadata(model)
