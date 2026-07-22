"""Static guardrails for production Isaac body-twist velocity control."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / "src" / "isaac_lab" / "direct_goal_env.py"
MANUAL_TEST = ROOT / "scripts" / "manual_amr4wd_motion_test.py"
VIEWER = ROOT / "scripts" / "view_amr4wd_isaac.py"
ASSET_SMOKE = ROOT / "scripts" / "verify_amr4wd_isaac.py"
ASSET_CONFIG = ROOT / "src" / "isaac_lab" / "amr4wd_asset.py"


def test_velocity_control_sources_parse() -> None:
    for path in (ENVIRONMENT, MANUAL_TEST, VIEWER, ASSET_SMOKE):
        ast.parse(path.read_text(encoding="utf-8"))


def test_direct_environment_uses_one_versioned_body_twist_contract() -> None:
    source = ENVIRONMENT.read_text(encoding="utf-8")
    assert "decimation = 6" in source
    assert "velocity_limit_sim=AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S" in source
    assert "damping=AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD" in source
    assert "set_joint_velocity_target" in source
    assert "AMR4WD_TRACK_WIDTH_M" in source
    assert "AMR4WD_WHEEL_RADIUS_M" in source
    assert "_wheel_direction_signs" in source
    assert "wheel_target_limit_rad_s" in source
    assert "set_joint_effort_target" not in source
    assert "wheel_effort_forward_nm" not in source
    assert "wheel_effort_turn_nm" not in source


def test_shared_wheel_actuator_limits_and_skid_steer_gain_are_explicit() -> None:
    source = ASSET_CONFIG.read_text(encoding="utf-8")
    assert "AMR4WD_WHEEL_EFFORT_LIMIT_NM = 18.0" in source
    assert "AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S = 28.0" in source
    assert "AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD = 10.0" in source


def test_all_robot_runtime_probes_use_velocity_targets() -> None:
    for path in (MANUAL_TEST, VIEWER, ASSET_SMOKE):
        source = path.read_text(encoding="utf-8")
        assert "set_joint_velocity_target" in source
        assert "velocity_limit_sim" in source
        assert "damping=AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD" in source
        assert "set_joint_effort_target" not in source
