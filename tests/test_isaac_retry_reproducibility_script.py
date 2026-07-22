"""Static contract tests for Isaac-only forced-retry runtime verifier."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_isaac_retry_reproducibility.py"
ACCEPTANCE = ROOT / "scripts" / "run_amr4wd_acceptance.cmd"


def test_forced_retry_verifier_is_parseable_without_local_isaac() -> None:
    ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_verifier_uses_public_exact_scenario_retry_api() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "env.capture_scenario(0)" in source
    assert "env.set_next_reset_scenario(0, original)" in source
    assert "env.reset()" in source
    assert "_scenarios_equal(original, restored, args.tolerance)" in source
    assert "_scenario_fingerprint(original)" in source


def test_verifier_forces_safe_invalid_state_failure() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'actions[0, 0] = float("nan")' in source
    assert "env.completed_invalid_state[0]" in source
    assert "env.FAILURE_INVALID_STATE" in source
    assert "env.FAILURE_REASON_NAMES[env.FAILURE_INVALID_STATE]" in source
    assert "torch.isfinite(rewards).all()" in source
    assert '"forced_failure_reason"' in source


def test_verifier_checks_cleared_state_and_unrelated_environment() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        '"episode_length_zero"',
        '"root_linear_velocity_zero"',
        '"root_angular_velocity_zero"',
        '"joint_velocity_zero"',
        '"previous_actions_zero"',
        '"delayed_actions_zero"',
        '"action_history_zero"',
        '"invalid_action_cleared"',
        '"path_length_zero"',
        '"completed_failure_reason_cleared"',
        "unrelated_environment_physical_unchanged",
        "unrelated_environment_scenario_unchanged",
    ):
        assert required in source


def test_verifier_proves_fixed_seed_and_exact_retry_bound() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "env.reset(seed=args.seed)" in source
    assert "fixed_seed_reproducible" in source
    assert "allowed_attempts = args.max_retries_per_test + 1" in source
    assert "range(1, allowed_attempts + 1)" in source
    assert '"retry_limit_enforced"' in source
    assert '"attempt_count"' in source
    assert '"all_retry_scenario_fingerprints_match"' in source


def test_verifier_writes_json_and_is_in_acceptance_suite() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    acceptance = ACCEPTANCE.read_text(encoding="utf-8")
    assert 'default=Path("artifacts/verification/forced_retry_reproducibility.json")' in source
    assert "output.write_text(json.dumps(report, indent=2)" in source
    assert "FORCED_RETRY_REPRODUCIBILITY_PASS=" in source
    assert '"verification_passed": False' in source
    assert "output_path.write_text(" in source
    assert "verify_isaac_retry_reproducibility.py" in acceptance
    assert "--max_retries_per_test 3" in acceptance
    assert "if errorlevel 1 exit /b 1" in acceptance
