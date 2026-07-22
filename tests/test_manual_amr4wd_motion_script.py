"""Static contract for remote-only manual PhysX motion acceptance test."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "manual_amr4wd_motion_test.py"


def test_manual_motion_script_is_parseable_without_isaac() -> None:
    ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_manual_motion_script_covers_required_commands() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"forward"',
        '"reverse"',
        '"positive_arc_turn"',
        '"negative_arc_turn"',
        '"rotate_in_place"',
        '"stop"',
        '"passed"',
    ):
        assert required in source


def test_manual_motion_script_records_full_physics_stability_evidence() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"start_pose_xyz_rpy"',
        '"end_pose_xyz_rpy"',
        '"all_state_values_finite"',
        '"max_abs_roll_rad"',
        '"max_abs_pitch_rad"',
        '"min_base_height_m"',
        '"max_base_height_m"',
        '"max_root_linear_velocity_mps"',
        '"max_root_angular_velocity_rad_s"',
        '"root_tilt_stable"',
        '"root_height_stable"',
    ):
        assert required in source


def test_manual_motion_script_tracks_peak_and_final_wheel_velocity_separately() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"peak_abs_wheel_velocity_by_joint_rad_s"',
        '"peak_abs_wheel_velocity_rad_s"',
        '"peak_abs_applied_effort_by_joint_nm"',
        '"peak_abs_applied_effort_nm"',
        '"initial_wheel_velocity_rad_s"',
        '"final_wheel_velocity_rad_s"',
        '"final_max_abs_wheel_velocity_rad_s"',
        '"wheel_velocity_limit"',
        "STOP_SPEED_RATIO",
    ):
        assert required in source


def test_manual_motion_script_proves_per_wheel_direction_and_pair_consistency() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"mean_wheel_velocity_rad_s"',
        '"forward_wheel_direction"',
        '"reverse_wheel_direction"',
        '"rotate_wheel_direction"',
        '"front_rear_wheel_consistency"',
        "AMR4WD_WHEEL_JOINTS",
    ):
        assert required in source


def test_manual_motion_report_declares_geometry_limits_and_stronger_path_checks() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"schema_version": 3',
        '"action_contract_version"',
        '"physical_contract"',
        '"wheel_radius_m"',
        '"track_width_m"',
        '"wheelbase_m"',
        '"wheel_effort_limit_nm"',
        '"wheel_target_limit_rad_s"',
        '"wheel_velocity_limit_rad_s"',
        '"forward_straightness"',
        '"reverse_straightness"',
        '"translation_m"',
        "MAX_ROTATE_TRANSLATION_M",
        "set_joint_velocity_target",
        "normalized_action_to_four_wheel_velocities_rad_s",
    ):
        assert required in source
