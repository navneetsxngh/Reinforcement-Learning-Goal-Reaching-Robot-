"""No-Isaac-runtime tests for exported Isaac policy input/output semantics."""
from __future__ import annotations

import numpy as np
import pytest

from src.isaac_lab.deployment_contract import (
    DEFAULT_ISAAC_GOAL_POLICY_CONTRACT,
    build_isaac_goal_observation,
    deployment_metadata,
    normalized_action_to_wheel_efforts_nm,
)


def test_isaac_observation_matches_direct_environment_formula():
    """Policy input follows direct_goal_env: distance/4.8, repeated bearing, v/0.65, w/2.2."""
    observation = build_isaac_goal_observation(
        pose_xy_yaw=[0.0, 0.0, 0.0],
        goal_xy=[2.4, 0.0],
        linear_velocity_mps=0.325,
        angular_velocity_radps=1.1,
    )
    assert observation.dtype == np.float32
    assert np.allclose(observation, [0.5, 0.0, 0.0, 0.5, 0.5])


def test_isaac_observation_wraps_bearing():
    """Robot-frame bearing stays continuous around +/-pi."""
    observation = build_isaac_goal_observation(
        pose_xy_yaw=[0.0, 0.0, np.pi - 0.01],
        goal_xy=[1.0, 0.0],
        linear_velocity_mps=0.0,
        angular_velocity_radps=0.0,
    )
    assert observation[1] == pytest.approx(-1.0 + 0.01 / np.pi, abs=1e-6)
    assert observation[1] == pytest.approx(observation[2])


def test_isaac_action_maps_to_same_wheel_efforts_as_direct_environment():
    """[forward, turn]=[1, 1] becomes [0.15, 0.45] Nm-equivalent efforts."""
    efforts = normalized_action_to_wheel_efforts_nm([1.0, 1.0])
    assert np.allclose(efforts, [0.15, 0.45])


def test_isaac_action_is_clipped_before_effort_mapping():
    """Out-of-range actor output cannot exceed simulation effort scale."""
    efforts = normalized_action_to_wheel_efforts_nm([10.0, -10.0])
    assert np.allclose(efforts, [0.45, 0.15])


def test_metadata_marks_policy_output_as_non_twist():
    """Prevents an exported wheel-effort policy being mistaken for /cmd_vel."""
    metadata = deployment_metadata(DEFAULT_ISAAC_GOAL_POLICY_CONTRACT)
    assert metadata["policy_output_is_twist"] is False
    assert "left=" in str(metadata["wheel_effort_mapping"])
