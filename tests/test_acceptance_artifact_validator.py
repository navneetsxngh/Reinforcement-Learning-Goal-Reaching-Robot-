"""Unit tests for final AMR4WD artifact consistency gate."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.validate_acceptance_artifacts import FINAL_COLUMNS, validate_acceptance
from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    write_policy_contract_sidecar,
)
from src.isaac_lab.training_metrics import (
    REQUIRED_PPO_METRICS,
    ScalarPoint,
    build_training_evidence_report,
    write_training_evidence_report,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(root: Path) -> Path:
    checkpoint = root / "best_model.pt"
    checkpoint.write_bytes(b"accepted-checkpoint")
    (root / "model_50.pt").write_bytes(b"periodic-checkpoint")
    (root / "model_final.pt").write_bytes(b"final-checkpoint")
    write_policy_contract_sidecar(root)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    scalar_series = {
        aliases[0]: [ScalarPoint(wall_time=1.0, step=0, value=0.1)]
        for aliases in REQUIRED_PPO_METRICS.values()
    }
    training_evidence = build_training_evidence_report(
        scalar_series=scalar_series,
        checkpoint_roots=[root],
        seed=20260716,
        num_envs=16,
        steps_per_env_per_iteration=48,
        requested_iterations=1,
        action_contract_version=ACTION_CONTRACT_VERSION,
    )
    training_evidence.update(
        {
            "selected_source_checkpoint": str((root / "model_final.pt").resolve()),
            "selected_checkpoint": str(checkpoint.resolve()),
            "selected_checkpoint_sha256": checkpoint_hash,
        }
    )
    write_training_evidence_report(training_evidence, root / "training_evidence.json")
    verify = root / "artifacts" / "verification"
    evaluate = root / "artifacts" / "evaluation"
    _write_json(
        verify / "manual_motion.json",
        {
            "passed": True,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "physical_contract": {"wheel_direction_signs": [1.0, 1.0, 1.0, 1.0]},
        },
    )
    _write_json(
        verify / "random_policy_smoke.json",
        {
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "action_mode": "random",
            "all_values_finite": True,
        },
    )
    _write_json(
        verify / "forced_retry_reproducibility.json",
        {
            "verification_passed": True,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "max_retries_per_test": 3,
            "attempt_count": 4,
            "retry_limit_enforced": True,
        },
    )
    for count, name in (
        (1, "direct_task_1_env_rendered.json"),
        (4, "direct_task_4_envs_rendered.json"),
        (16, "direct_task_16_envs_headless.json"),
    ):
        _write_json(
            verify / name,
            {
                "verification_passed": True,
                "action_contract_version": ACTION_CONTRACT_VERSION,
                "configuration": {
                    "num_envs": count,
                    "action_contract_version": ACTION_CONTRACT_VERSION,
                    "control_dt_s": 0.05,
                },
                "launch_mode": {
                    "headless_requested": count == 16,
                    "interactive_viewer_requested": count in (1, 4),
                    "environment_render_mode": None,
                    "render_interval_physics_steps": 6,
                },
                "parallel_environment_probe": {"independent_reset_passed": True},
                "policy_load_probe": {
                    "loaded": True,
                    "checkpoint_sha256": checkpoint_hash,
                },
                "task": {
                    "asset_usd_sha256": "asset-hash",
                    "gym_task_id": "Isaac-AMR4WD-Navigation-Direct-v0",
                    "gym_make_used": True,
                },
            },
        )
    _write_json(
        evaluate / "summary.json",
        {
            "checkpoint_sha256": checkpoint_hash,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "nominal_scenario_count": 100,
            "nominal_first_attempt_success_rate": 0.93,
            "nominal_success_after_retry_rate": 0.04,
            "nominal_persistent_failure_rate": 0.03,
            "nominal_empty_world_success_rate": 0.97,
            "first_attempt_success_rate": 0.80,
            "success_after_retry_rate": 0.10,
            "persistent_failure_rate": 0.10,
            "average_time_to_goal_s": 5.0,
            "average_final_distance_m": 0.2,
            "average_path_efficiency": 0.82,
        },
    )
    _write_json(
        evaluate / "detailed_episodes.json",
        {
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "attempts": [{"planned_trajectory_m": [[0.0, 0.0], [1.0, 1.0]]}],
        },
    )
    evaluate.mkdir(parents=True, exist_ok=True)
    for name in ("attempts.csv", "failures.csv"):
        (evaluate / name).write_text("scenario\n", encoding="utf-8")
    with (evaluate / "scenario_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(FINAL_COLUMNS)
    (evaluate / "trajectories.png").write_bytes(b"x" * 100)
    video = evaluate / "videos" / "best_policy" / "episode.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"v" * 10_100)
    video_hash = hashlib.sha256(video.read_bytes()).hexdigest()
    _write_json(
        evaluate / "best_policy_video.json",
        {
            "passed": True,
            "task_id": "Isaac-AMR4WD-Navigation-Direct-v0",
            "checkpoint_sha256": checkpoint_hash,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "num_envs": 1,
            "recording": {
                "enable_cameras_requested": True,
                "render_mode": "rgb_array",
                "wrapper": "gymnasium.wrappers.RecordVideo",
                "video_path": str(video.resolve()),
                "video_bytes": video.stat().st_size,
                "video_sha256": video_hash,
                "mp4_ftyp_header_verified": True,
                "minimum_mp4_bytes": 10_000,
            },
        },
    )
    return checkpoint


def test_complete_consistent_evidence_passes(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    report = validate_acceptance(checkpoint, tmp_path)
    assert report["acceptance_passed"] is True
    assert report["parallel_environment_counts"] == [1, 4, 16]
    assert report["direct_launch_modes"]["1"]["headless_requested"] is False
    assert report["direct_launch_modes"]["4"]["interactive_viewer_requested"] is True
    assert report["direct_launch_modes"]["16"]["headless_requested"] is True
    assert report["nominal_success_rate"] == pytest.approx(0.93)
    assert report["nominal_first_attempt_success_rate"] == pytest.approx(0.93)
    assert report["nominal_success_after_retry_rate"] == pytest.approx(0.04)
    assert report["nominal_persistent_failure_rate"] == pytest.approx(0.03)
    assert report["nominal_success_rate_after_retries"] == pytest.approx(0.97)
    assert report["training_environment_steps"] == 16 * 48
    assert report["training_evidence_sha256"]
    assert report["best_policy_video_sha256"]
    assert report["best_policy_video_bytes"] >= 10_000
    assert report["best_policy_video_recording"]["render_mode"] == "rgb_array"
    assert set(report["training_metrics"]) == set(REQUIRED_PPO_METRICS)
    assert report["action_contract_version"] == ACTION_CONTRACT_VERSION


def test_checkpoint_mismatch_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    summary_path = tmp_path / "artifacts" / "evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["checkpoint_sha256"] = "wrong"
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_acceptance(checkpoint, tmp_path)


def test_missing_best_policy_video_report_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    (tmp_path / "artifacts" / "evaluation" / "best_policy_video.json").unlink()
    with pytest.raises(FileNotFoundError, match="best_policy_video.json"):
        validate_acceptance(checkpoint, tmp_path)


def test_failed_or_mismatched_best_policy_video_report_is_rejected(
    tmp_path: Path,
) -> None:
    checkpoint = _fixture(tmp_path)
    report_path = tmp_path / "artifacts" / "evaluation" / "best_policy_video.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["passed"] = False
    _write_json(report_path, report)
    with pytest.raises(ValueError, match="video report did not pass"):
        validate_acceptance(checkpoint, tmp_path)

    report["passed"] = True
    report["checkpoint_sha256"] = "wrong"
    _write_json(report_path, report)
    with pytest.raises(ValueError, match="video checkpoint hash mismatch"):
        validate_acceptance(checkpoint, tmp_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("small", "MP4 too small"),
        ("bad_header", "lacks ftyp header"),
        ("bad_hash", "MP4 hash mismatch"),
    ),
)
def test_best_policy_mp4_bytes_are_independently_verified(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    checkpoint = _fixture(tmp_path)
    report_path = tmp_path / "artifacts" / "evaluation" / "best_policy_video.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    video = Path(report["recording"]["video_path"])
    if mutation == "small":
        video.write_bytes(b"\x00\x00\x00\x18ftypisom")
        report["recording"]["video_bytes"] = video.stat().st_size
        report["recording"]["video_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    elif mutation == "bad_header":
        video.write_bytes(b"not-an-mp4" + b"v" * 10_100)
        report["recording"]["video_bytes"] = video.stat().st_size
        report["recording"]["video_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    else:
        report["recording"]["video_sha256"] = "wrong"
    _write_json(report_path, report)
    with pytest.raises(ValueError, match=message):
        validate_acceptance(checkpoint, tmp_path)


def test_missing_training_evidence_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    (tmp_path / "training_evidence.json").unlink()

    with pytest.raises(FileNotFoundError, match="training_evidence.json"):
        validate_acceptance(checkpoint, tmp_path)


def test_incomplete_training_metrics_are_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    evidence_path = tmp_path / "training_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    del evidence["metrics"]["kl_divergence"]
    evidence["all_required_metrics_present"] = False
    evidence["missing_required_metrics"] = ["kl_divergence"]
    _write_json(evidence_path, evidence)

    with pytest.raises(ValueError, match="required metrics incomplete"):
        validate_acceptance(checkpoint, tmp_path)


def test_training_evidence_must_inventory_accepted_checkpoint_hash(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    evidence_path = tmp_path / "training_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["selected_checkpoint_sha256"] = "wrong"
    _write_json(evidence_path, evidence)

    with pytest.raises(ValueError, match="selected checkpoint hash"):
        validate_acceptance(checkpoint, tmp_path)


def test_incomplete_checkpoint_inventory_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    evidence_path = tmp_path / "training_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["all_required_checkpoint_types_present"] = False
    evidence["checkpoints"]["has_final"] = False
    evidence["checkpoints"]["missing_required_types"] = ["final"]
    _write_json(evidence_path, evidence)

    with pytest.raises(ValueError, match="checkpoint inventory incomplete"):
        validate_acceptance(checkpoint, tmp_path)


def test_training_evidence_checkpoint_files_are_rehashed(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    (tmp_path / "model_final.pt").write_bytes(b"mutated-after-evidence")

    with pytest.raises(ValueError, match="checkpoint (size|hash) mismatch"):
        validate_acceptance(checkpoint, tmp_path)


def test_below_threshold_nominal_policy_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    summary_path = tmp_path / "artifacts" / "evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["nominal_first_attempt_success_rate"] = 0.89
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="below 90.0%"):
        validate_acceptance(checkpoint, tmp_path)


def test_retry_recovery_cannot_raise_first_attempt_nominal_gate(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    summary_path = tmp_path / "artifacts" / "evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["nominal_first_attempt_success_rate"] = 0.89
    summary["nominal_success_after_retry_rate"] = 0.11
    summary["nominal_persistent_failure_rate"] = 0.0
    summary["nominal_empty_world_success_rate"] = 1.0
    _write_json(summary_path, summary)

    with pytest.raises(ValueError, match="first-attempt success"):
        validate_acceptance(checkpoint, tmp_path)


def test_missing_first_attempt_nominal_metric_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    summary_path = tmp_path / "artifacts" / "evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    del summary["nominal_first_attempt_success_rate"]
    _write_json(summary_path, summary)

    with pytest.raises(ValueError, match="first-attempt success"):
        validate_acceptance(checkpoint, tmp_path)


def test_mixed_action_contract_evidence_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    smoke_path = tmp_path / "artifacts" / "verification" / "random_policy_smoke.json"
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    smoke["action_contract_version"] = "amr4wd_wheel_effort_v0"
    _write_json(smoke_path, smoke)
    with pytest.raises(ValueError, match="smoke action contract mismatch"):
        validate_acceptance(checkpoint, tmp_path)


@pytest.mark.parametrize(
    ("filename", "headless", "interactive", "message"),
    (
        ("direct_task_1_env_rendered.json", True, False, "headless launch-mode mismatch"),
        ("direct_task_4_envs_rendered.json", True, False, "headless launch-mode mismatch"),
        (
            "direct_task_1_env_rendered.json",
            False,
            False,
            "interactive-viewer launch-mode mismatch",
        ),
        (
            "direct_task_16_envs_headless.json",
            False,
            True,
            "headless launch-mode mismatch",
        ),
        (
            "direct_task_16_envs_headless.json",
            True,
            True,
            "interactive-viewer launch-mode mismatch",
        ),
    ),
)
def test_direct_report_with_wrong_launch_mode_is_rejected(
    tmp_path: Path,
    filename: str,
    headless: bool,
    interactive: bool,
    message: str,
) -> None:
    checkpoint = _fixture(tmp_path)
    path = tmp_path / "artifacts" / "verification" / filename
    report = json.loads(path.read_text(encoding="utf-8"))
    report["launch_mode"]["headless_requested"] = headless
    report["launch_mode"]["interactive_viewer_requested"] = interactive
    _write_json(path, report)

    with pytest.raises(ValueError, match=message):
        validate_acceptance(checkpoint, tmp_path)


def test_direct_report_without_launch_mode_is_rejected(tmp_path: Path) -> None:
    checkpoint = _fixture(tmp_path)
    path = (
        tmp_path
        / "artifacts"
        / "verification"
        / "direct_task_1_env_rendered.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    del report["launch_mode"]
    _write_json(path, report)

    with pytest.raises(ValueError, match="launch-mode evidence missing"):
        validate_acceptance(checkpoint, tmp_path)
