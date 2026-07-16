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
        "asset_usd_sha256",
        "wheel_joint_names",
        "observation_probe",
        "action_physics_probe",
        "max_displacement_m",
        "max_wheel_velocity_rad_s",
        "policy_load_probe",
        "DIRECT_TASK_VERIFICATION_PASS",
    ):
        assert required_text in source


def test_direct_task_verifier_supports_optional_rsl_rl_checkpoint_proof():
    """Policy load check remains optional, so task proof works before training."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'parser.add_argument("--checkpoint"' in source
    assert "build_actor_from_checkpoint(checkpoint)" in source
    assert '"all_actions_finite": True' in source
