"""Validate complete AMR4WD acceptance evidence from one checkpoint/revision."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    validate_checkpoint_policy_contract,
)
from src.isaac_lab.training_metrics import REQUIRED_PPO_METRICS


ROOT = Path(__file__).resolve().parents[1]
FINAL_COLUMNS = (
    "Scenario",
    "Seed",
    "Attempts",
    "Retries",
    "Result",
    "Failure Reason",
    "Time to Goal",
    "Final Distance",
)
MINIMUM_ACCEPTANCE_MP4_BYTES = 10_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required acceptance artifact missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _validate_training_evidence(
    checkpoint: Path, checkpoint_hash: str
) -> tuple[Path, dict[str, object]]:
    """Validate event-derived metrics and periodic/final/best checkpoint proof."""
    evidence_path = checkpoint.parent / "training_evidence.json"
    evidence = _load_json(evidence_path)
    if evidence.get("action_contract_version") != ACTION_CONTRACT_VERSION:
        raise ValueError("Training evidence action contract mismatch")
    if evidence.get("selected_checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Training evidence selected checkpoint hash mismatch")
    selected_path = evidence.get("selected_checkpoint")
    if selected_path is None or Path(str(selected_path)).resolve() != checkpoint:
        raise ValueError("Training evidence selected checkpoint path mismatch")

    metrics = evidence.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Training evidence metrics missing")
    missing_metrics = sorted(set(REQUIRED_PPO_METRICS).difference(metrics))
    if (
        evidence.get("all_required_metrics_present") is not True
        or evidence.get("missing_required_metrics") != []
        or missing_metrics
    ):
        raise ValueError(f"Training evidence required metrics incomplete: {missing_metrics}")
    for name in REQUIRED_PPO_METRICS:
        metric = metrics.get(name)
        if not isinstance(metric, dict):
            raise ValueError(f"Training evidence metric malformed: {name}")
        if int(metric.get("sample_count", 0)) < 1:
            raise ValueError(f"Training evidence metric has no samples: {name}")
        if not math.isfinite(float(metric.get("latest_value", float("nan")))):
            raise ValueError(f"Training evidence metric is non-finite: {name}")

    requested_iterations = int(evidence.get("requested_iterations", 0))
    completed_iterations = int(evidence.get("completed_iterations_from_logs", 0))
    requested_steps = int(evidence.get("requested_environment_steps", 0))
    completed_steps = int(evidence.get("completed_environment_steps_from_logs", 0))
    if requested_iterations < 1 or completed_iterations < requested_iterations:
        raise ValueError(
            "Training evidence does not prove requested iterations completed: "
            f"{completed_iterations}/{requested_iterations}"
        )
    if requested_steps < 1 or completed_steps < requested_steps:
        raise ValueError(
            "Training evidence does not prove requested environment steps completed: "
            f"{completed_steps}/{requested_steps}"
        )

    inventory = evidence.get("checkpoints")
    if not isinstance(inventory, dict):
        raise ValueError("Training evidence checkpoint inventory missing")
    if (
        evidence.get("all_required_checkpoint_types_present") is not True
        or inventory.get("missing_required_types") != []
        or int(inventory.get("periodic_count", 0)) < 1
        or inventory.get("has_final") is not True
        or inventory.get("has_best") is not True
    ):
        raise ValueError("Training evidence checkpoint inventory incomplete")
    records = inventory.get("records")
    if not isinstance(records, list):
        raise ValueError("Training evidence checkpoint records missing")
    verified_kinds: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Training evidence checkpoint record malformed")
        kind = str(record.get("kind", ""))
        if kind not in {"periodic", "final", "best"}:
            continue
        recorded_path = Path(str(record.get("path", "")))
        if not recorded_path.is_file():
            raise FileNotFoundError(
                f"Training evidence checkpoint file missing: {recorded_path}"
            )
        if int(record.get("size_bytes", -1)) != recorded_path.stat().st_size:
            raise ValueError(f"Training evidence checkpoint size mismatch: {recorded_path}")
        if record.get("sha256") != _sha256(recorded_path):
            raise ValueError(f"Training evidence checkpoint hash mismatch: {recorded_path}")
        verified_kinds.add(kind)
    missing_verified_kinds = {"periodic", "final", "best"}.difference(verified_kinds)
    if missing_verified_kinds:
        raise ValueError(
            "Training evidence lacks verified checkpoint types: "
            f"{sorted(missing_verified_kinds)}"
        )
    accepted_records = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("kind") == "best"
        and record.get("sha256") == checkpoint_hash
    ]
    if not accepted_records:
        raise ValueError("Accepted checkpoint hash absent from training evidence inventory")
    return evidence_path, evidence


def _validate_policy_video(
    video_report_path: Path,
    checkpoint_hash: str,
) -> tuple[dict[str, object], Path]:
    """Verify recorded policy evidence against checkpoint and MP4 bytes.

    Report claims are never trusted alone. Acceptance reopens the MP4, checks
    its minimum size and container header, then recomputes SHA-256.
    """

    report = _load_json(video_report_path)
    if report.get("passed") is not True:
        raise ValueError("Best-policy video report did not pass")
    if report.get("action_contract_version") != ACTION_CONTRACT_VERSION:
        raise ValueError("Best-policy video action contract mismatch")
    if report.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Best-policy video checkpoint hash mismatch")
    if report.get("task_id") != "Isaac-AMR4WD-Navigation-Direct-v0":
        raise ValueError("Best-policy video Gym task ID mismatch")
    if int(report.get("num_envs", -1)) != 1:
        raise ValueError("Best-policy video must record exactly one environment")

    recording = report.get("recording")
    if not isinstance(recording, dict):
        raise ValueError("Best-policy video recording metadata missing")
    if recording.get("enable_cameras_requested") is not True:
        raise ValueError("Best-policy video lacks camera-launch evidence")
    if recording.get("render_mode") != "rgb_array":
        raise ValueError("Best-policy video render mode mismatch")
    if recording.get("wrapper") != "gymnasium.wrappers.RecordVideo":
        raise ValueError("Best-policy video wrapper evidence mismatch")
    if recording.get("mp4_ftyp_header_verified") is not True:
        raise ValueError("Best-policy video report lacks MP4 header proof")

    raw_path = recording.get("video_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Best-policy video path missing")
    video_path = Path(raw_path).expanduser()
    if not video_path.is_absolute():
        video_path = (ROOT / video_path).resolve()
    else:
        video_path = video_path.resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Required best-policy MP4 missing: {video_path}")

    actual_size = video_path.stat().st_size
    reported_minimum = int(recording.get("minimum_mp4_bytes", 0))
    required_size = max(MINIMUM_ACCEPTANCE_MP4_BYTES, reported_minimum)
    if actual_size < required_size:
        raise ValueError(
            "Best-policy MP4 too small: "
            f"{actual_size} bytes; acceptance requires {required_size}"
        )
    if int(recording.get("video_bytes", -1)) != actual_size:
        raise ValueError("Best-policy MP4 size mismatch")
    with video_path.open("rb") as stream:
        header = stream.read(64)
    if b"ftyp" not in header:
        raise ValueError("Best-policy MP4 lacks ftyp header")
    actual_hash = _sha256(video_path)
    if recording.get("video_sha256") != actual_hash:
        raise ValueError("Best-policy MP4 hash mismatch")
    return report, video_path


def validate_acceptance(
    checkpoint: Path,
    project_root: Path = ROOT,
    minimum_nominal_success: float = 0.90,
) -> dict[str, object]:
    """Reject stale, mixed, missing, or below-threshold acceptance evidence."""
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    if not 0.0 <= minimum_nominal_success <= 1.0:
        raise ValueError("minimum_nominal_success must be in [0, 1]")
    checkpoint_policy_contract = validate_checkpoint_policy_contract(checkpoint)
    checkpoint_hash = _sha256(checkpoint)
    training_evidence_path, training_evidence = _validate_training_evidence(
        checkpoint, checkpoint_hash
    )
    verification = project_root / "artifacts" / "verification"
    evaluation = project_root / "artifacts" / "evaluation"

    policy_video_report_path = evaluation / "best_policy_video.json"
    policy_video_report, policy_video_path = _validate_policy_video(
        policy_video_report_path, checkpoint_hash
    )

    manual = _load_json(verification / "manual_motion.json")
    smoke = _load_json(verification / "random_policy_smoke.json")
    retry = _load_json(verification / "forced_retry_reproducibility.json")
    for name, artifact in (("manual", manual), ("smoke", smoke), ("retry", retry)):
        if artifact.get("action_contract_version") != ACTION_CONTRACT_VERSION:
            raise ValueError(f"{name} action contract mismatch")
    if manual.get("passed") is not True:
        raise ValueError("Manual AMR motion evidence did not pass")
    physical_contract = manual.get("physical_contract")
    if not isinstance(physical_contract, dict) or physical_contract.get(
        "wheel_direction_signs"
    ) != checkpoint_policy_contract.get("wheel_direction_signs"):
        raise ValueError("Manual motion wheel signs do not match checkpoint contract")
    if smoke.get("action_mode") != "random" or smoke.get("all_values_finite") is not True:
        raise ValueError("Seeded random-policy smoke evidence did not pass")
    if retry.get("verification_passed") is not True:
        raise ValueError("Forced retry/reproducibility evidence did not pass")
    expected_attempts = int(retry["max_retries_per_test"]) + 1
    if retry.get("retry_limit_enforced") is not True or int(retry["attempt_count"]) != expected_attempts:
        raise ValueError("Forced retry evidence does not enforce configured retry limit")

    direct_files = {
        1: verification / "direct_task_1_env_rendered.json",
        4: verification / "direct_task_4_envs_rendered.json",
        16: verification / "direct_task_16_envs_headless.json",
    }
    direct_reports: dict[int, dict[str, object]] = {}
    asset_hashes: set[str] = set()
    for count, path in direct_files.items():
        report = _load_json(path)
        if report.get("verification_passed") is not True:
            raise ValueError(f"Direct task verification failed for {count} environments")
        if report.get("action_contract_version") != ACTION_CONTRACT_VERSION:
            raise ValueError(f"Direct task action contract mismatch for {count} environments")
        configuration = report.get("configuration")
        if not isinstance(configuration, dict) or int(configuration.get("num_envs", -1)) != count:
            raise ValueError(f"Direct task report count mismatch: {path}")
        if configuration.get("action_contract_version") != ACTION_CONTRACT_VERSION:
            raise ValueError(f"Direct task configuration contract mismatch: {path}")
        if abs(
            float(configuration.get("control_dt_s", -1.0))
            - float(checkpoint_policy_contract["control_dt_s"])
        ) > 1.0e-9:
            raise ValueError(f"Direct task control frequency mismatch: {path}")
        launch_mode = report.get("launch_mode")
        if not isinstance(launch_mode, dict):
            raise ValueError(f"Direct task launch-mode evidence missing: {path}")
        expected_headless = count == 16
        expected_interactive = count in (1, 4)
        if launch_mode.get("headless_requested") is not expected_headless:
            raise ValueError(
                f"Direct task headless launch-mode mismatch for {count} environments: {path}"
            )
        if launch_mode.get("interactive_viewer_requested") is not expected_interactive:
            raise ValueError(
                "Direct task interactive-viewer launch-mode mismatch for "
                f"{count} environments: {path}"
            )
        parallel = report.get("parallel_environment_probe")
        if not isinstance(parallel, dict) or parallel.get("independent_reset_passed") is not True:
            raise ValueError(f"Independent reset proof missing for {count} environments")
        policy = report.get("policy_load_probe")
        if not isinstance(policy, dict) or policy.get("loaded") is not True:
            raise ValueError(f"Checkpoint load proof missing for {count} environments")
        if policy.get("checkpoint_sha256") != checkpoint_hash:
            raise ValueError(f"Checkpoint hash mismatch in {path}")
        task = report.get("task")
        if not isinstance(task, dict) or not task.get("asset_usd_sha256"):
            raise ValueError(f"Asset hash missing in {path}")
        if task.get("gym_task_id") != "Isaac-AMR4WD-Navigation-Direct-v0":
            raise ValueError(f"Registered Gym task ID mismatch in {path}")
        if task.get("gym_make_used") is not True:
            raise ValueError(f"Registered Gym runtime proof missing in {path}")
        asset_hashes.add(str(task["asset_usd_sha256"]))
        direct_reports[count] = report
    if len(asset_hashes) != 1:
        raise ValueError("Direct task reports use different robot asset revisions")

    summary = _load_json(evaluation / "summary.json")
    if summary.get("action_contract_version") != ACTION_CONTRACT_VERSION:
        raise ValueError("Evaluation summary action contract mismatch")
    if summary.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Evaluation checkpoint hash does not match accepted checkpoint")
    nominal_count = int(summary.get("nominal_scenario_count", 0))
    nominal_rate = summary.get("nominal_first_attempt_success_rate")
    if nominal_count < 100:
        raise ValueError(f"Need at least 100 nominal episodes, found {nominal_count}")
    if nominal_rate is None or float(nominal_rate) < minimum_nominal_success:
        raise ValueError(
            "Nominal first-attempt success "
            f"{nominal_rate!r} is below {minimum_nominal_success:.1%}"
        )
    for metric in (
        "nominal_success_after_retry_rate",
        "nominal_persistent_failure_rate",
        "nominal_empty_world_success_rate",
    ):
        if summary.get(metric) is None:
            raise ValueError(f"Required nominal evaluation metric missing: {metric}")
    for metric in (
        "first_attempt_success_rate",
        "success_after_retry_rate",
        "persistent_failure_rate",
        "average_time_to_goal_s",
        "average_final_distance_m",
        "average_path_efficiency",
    ):
        if metric not in summary:
            raise ValueError(f"Required evaluation metric missing: {metric}")

    detailed = _load_json(evaluation / "detailed_episodes.json")
    if detailed.get("action_contract_version") != ACTION_CONTRACT_VERSION:
        raise ValueError("Detailed evaluation action contract mismatch")
    attempts = detailed.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("Detailed evaluation contains no measured attempts")
    if not any(record.get("planned_trajectory_m") for record in attempts if isinstance(record, dict)):
        raise ValueError("Detailed evaluation contains no A* reference trajectory")

    for csv_name in ("attempts.csv", "failures.csv", "scenario_metrics.csv"):
        path = evaluation / csv_name
        if not path.is_file():
            raise FileNotFoundError(f"Required acceptance artifact missing: {path}")
    with (evaluation / "scenario_metrics.csv").open(newline="", encoding="utf-8") as stream:
        fieldnames = tuple(csv.DictReader(stream).fieldnames or ())
    if fieldnames != FINAL_COLUMNS:
        raise ValueError(f"Scenario table columns mismatch: {fieldnames}")
    plot = evaluation / "trajectories.png"
    if not plot.is_file() or plot.stat().st_size < 100:
        raise ValueError("Trajectory plot missing or empty")

    return {
        "schema_version": 3,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "checkpoint_policy_contract": checkpoint_policy_contract,
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "acceptance_passed": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "best_policy_video_report": str(policy_video_report_path.resolve()),
        "best_policy_video_report_sha256": _sha256(policy_video_report_path),
        "best_policy_video": str(policy_video_path),
        "best_policy_video_sha256": _sha256(policy_video_path),
        "best_policy_video_bytes": policy_video_path.stat().st_size,
        "best_policy_video_recording": policy_video_report["recording"],
        "training_evidence": str(training_evidence_path.resolve()),
        "training_evidence_sha256": _sha256(training_evidence_path),
        "training_metrics": training_evidence["metrics"],
        "training_environment_steps": training_evidence[
            "completed_environment_steps_from_logs"
        ],
        "asset_usd_sha256": next(iter(asset_hashes)),
        "parallel_environment_counts": sorted(direct_reports),
        "rendered_environment_counts": [1, 4],
        "headless_environment_counts": [16],
        "direct_launch_modes": {
            str(count): report["launch_mode"]
            for count, report in sorted(direct_reports.items())
        },
        "nominal_episode_count": nominal_count,
        "nominal_success_rate": float(nominal_rate),
        "nominal_first_attempt_success_rate": float(nominal_rate),
        "nominal_success_after_retry_rate": summary["nominal_success_after_retry_rate"],
        "nominal_persistent_failure_rate": summary["nominal_persistent_failure_rate"],
        "nominal_success_rate_after_retries": summary["nominal_empty_world_success_rate"],
        "first_attempt_success_rate": summary["first_attempt_success_rate"],
        "success_after_retry_rate": summary["success_after_retry_rate"],
        "persistent_failure_rate": summary["persistent_failure_rate"],
        "average_time_to_goal_s": summary["average_time_to_goal_s"],
        "average_final_distance_m": summary["average_final_distance_m"],
        "average_path_efficiency": summary["average_path_efficiency"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--minimum_nominal_success", type=float, default=0.90)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/verification/acceptance_summary.json"),
    )
    args = parser.parse_args()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = validate_acceptance(
            args.checkpoint, ROOT, args.minimum_nominal_success
        )
    except Exception as error:
        output.write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "action_contract_version": ACTION_CONTRACT_VERSION,
                    "acceptance_passed": False,
                    "error": f"{type(error).__name__}: {error}",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        raise
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"AMR4WD_ACCEPTANCE_PASS={output}")


if __name__ == "__main__":
    main()
