"""Static coverage for end-to-end remote acceptance command."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_amr4wd_acceptance.cmd"


def test_acceptance_script_runs_required_environment_counts_and_retry_evaluation() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "--num_envs 1" in text
    assert "--num_envs 4" in text
    assert "--headless --num_envs 16" in text
    assert "direct_task_1_env_rendered.json" in text
    assert "direct_task_4_envs_rendered.json" in text
    assert "direct_task_16_envs_headless.json" in text
    assert "manual_amr4wd_motion_test.py" in text
    assert text.index("validate_policy_contract.py") < text.index(
        "manual_amr4wd_motion_test.py"
    )
    assert "verify_isaac_lab_direct_task.py" in text
    assert "--max_retries_per_test 3" in text
    assert "plot_isaac_lab_evaluation.py" in text
    assert "record_isaac_lab_policy.py" in text
    assert "best_policy_video.json" in text
    assert "--headless" in text
    assert text.index("record_isaac_lab_policy.py") < text.index(
        "validate_acceptance_artifacts.py"
    )
