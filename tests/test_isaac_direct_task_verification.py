"""Local source-contract checks for remote Isaac DirectRLEnv verification."""
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_isaac_lab_direct_task.py"


def test_direct_task_verifier_is_parseable_without_isaac_installation():
    """Keep remote-only verifier syntactically valid on local non-Isaac machines."""
    ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_direct_task_verifier_records_claim_critical_evidence_fields():
    """Report must prove asset, DirectRLEnv, observations, physical action, policy load."""
    source = SCRIPT.read_text(encoding="utf-8")
    for required_text in (
        "is_direct_rl_env",
        "gym_task_id",
        "gym_make_used",
        "gym_wrapper_class",
        "asset_usd_sha256",
        "action_contract_version",
        "wheel_joint_names",
        "observation_probe",
        "action_physics_probe",
        "parallel_environment_probe",
        "independent_reset_passed",
        "exact_scenario_restored",
        "reset_state_cleared",
        "finite_steps_checked",
        "peak_displacement_per_environment_m",
        "rewards_shape",
        "terminated_shape",
        "truncated_shape",
        "max_displacement_m",
        "max_wheel_velocity_rad_s",
        "nominal_body_twist_v_mps_omega_radps",
        "nominal_wheel_velocity_targets_rad_s",
        "post_randomization_wheel_velocity_targets_first_environment_rad_s",
        "policy_load_probe",
        "launch_mode",
        "headless_requested",
        "interactive_viewer_requested",
        "render_interval_physics_steps",
        "viewport_capture",
        "DIRECT_TASK_VERIFICATION_PASS",
    ):
        assert required_text in source
    assert "env.set_next_reset_scenario(0, retry_scenario)" in source
    assert "reset_observations, _ = env.reset()" in source
    assert "gym.make(AMR4WD_TASK_ID, cfg=cfg)" in source
    assert "env = gym_environment.unwrapped" in source


def test_direct_task_verifier_has_fail_closed_optional_viewport_capture():
    """Rendered evidence can capture PNG, while headless misuse is rejected."""

    source = SCRIPT.read_text(encoding="utf-8")
    assert '"--viewport_screenshot"' in source
    assert "capture_viewport_to_file" in source
    assert "get_active_viewport" in source
    assert "if args.viewport_screenshot is not None and args.headless" in source
    assert '"captured": True' in source
    assert '"sha256": _sha256(output)' in source
    assert "output.stat().st_size < 100" in source


def test_direct_task_verifier_supports_optional_rsl_rl_checkpoint_proof():
    """Policy load check remains optional, so task proof works before training."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'parser.add_argument("--checkpoint"' in source
    assert "build_actor_from_checkpoint(checkpoint)" in source
    assert '"all_actions_finite": True' in source
