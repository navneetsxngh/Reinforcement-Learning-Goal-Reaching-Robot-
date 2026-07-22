"""Retry accounting and artifact writing for Isaac Lab acceptance evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean


FINAL_RESULT_FIRST = "Passed on first attempt"
FINAL_RESULT_RETRY = "Passed after retry"
FINAL_RESULT_FAILED = "Failed after maximum retries"


@dataclass(frozen=True)
class AttemptRecord:
    """Measured result from one policy attempt on one unchanged scenario."""

    scenario: str
    seed: int
    category: str
    attempt: int
    retry: int
    passed: bool
    failure_reason: str
    time_to_goal_s: float | None
    final_distance_m: float
    reward: float
    steps: int
    path_length_m: float
    path_efficiency: float
    episode_duration_s: float


def _checkpoint_sha256(checkpoint: str) -> str | None:
    path = Path(checkpoint)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def final_result(records: list[AttemptRecord]) -> str:
    """Classify scenario result while enforcing ordered attempts."""
    if not records:
        raise ValueError("at least one attempt is required")
    expected = list(range(1, len(records) + 1))
    if [record.attempt for record in records] != expected:
        raise ValueError("attempt numbers must be consecutive and start at 1")
    first_success = next((record.attempt for record in records if record.passed), None)
    if first_success == 1:
        return FINAL_RESULT_FIRST
    if first_success is not None:
        return FINAL_RESULT_RETRY
    return FINAL_RESULT_FAILED


def should_retry(records: list[AttemptRecord], max_retries: int) -> bool:
    """Return true only after failure and while retry budget remains."""
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")
    if not records or records[-1].passed:
        return False
    retries_used = len(records) - 1
    return retries_used < max_retries


def summarize_attempts(
    attempts: list[AttemptRecord],
    checkpoint: str,
    max_retries: int,
    action_contract_version: str,
) -> dict[str, object]:
    """Create project-level and per-scenario acceptance metrics."""
    if not attempts:
        raise ValueError("attempts cannot be empty")
    if not action_contract_version.strip():
        raise ValueError("action_contract_version cannot be empty")
    grouped: dict[tuple[str, int], list[AttemptRecord]] = {}
    for record in attempts:
        grouped.setdefault((record.scenario, record.seed), []).append(record)

    scenarios: list[dict[str, object]] = []
    for (scenario, seed), records in grouped.items():
        status = final_result(records)
        terminal = next((record for record in records if record.passed), records[-1])
        scenarios.append(
            {
                "Scenario": scenario,
                "Seed": seed,
                "Category": terminal.category,
                "Attempts": len(records),
                "Retries": len(records) - 1,
                "Result": status,
                "Failure Reason": "" if terminal.passed else terminal.failure_reason,
                "Time to Goal": terminal.time_to_goal_s,
                "Final Distance": terminal.final_distance_m,
                "Reward": terminal.reward,
                "Path Length": terminal.path_length_m,
                "Path Efficiency": terminal.path_efficiency,
                "Episode Duration": terminal.episode_duration_s,
            }
        )

    scenario_count = len(scenarios)
    first = sum(row["Result"] == FINAL_RESULT_FIRST for row in scenarios)
    retry = sum(row["Result"] == FINAL_RESULT_RETRY for row in scenarios)
    failed = sum(row["Result"] == FINAL_RESULT_FAILED for row in scenarios)
    successful_times = [float(row["Time to Goal"]) for row in scenarios if row["Time to Goal"] is not None]
    final_distances = [float(row["Final Distance"]) for row in scenarios]
    nominal_rows = [row for row in scenarios if row["Category"] == "nominal"]
    nominal_first_attempt_successes = sum(
        row["Result"] == FINAL_RESULT_FIRST for row in nominal_rows
    )
    nominal_retry_successes = sum(
        row["Result"] == FINAL_RESULT_RETRY for row in nominal_rows
    )
    nominal_persistent_failures = sum(
        row["Result"] == FINAL_RESULT_FAILED for row in nominal_rows
    )
    collision_failures = sum(row["Failure Reason"] == "collision" for row in scenarios)
    timeout_failures = sum(
        row["Failure Reason"] in {"timeout", "insufficient_progress"} for row in scenarios
    )
    boundary_failures = sum(row["Failure Reason"] == "boundary_exit" for row in scenarios)
    invalid_failures = sum(row["Failure Reason"] == "invalid_state" for row in scenarios)
    return {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "checkpoint_sha256": _checkpoint_sha256(checkpoint),
        "action_contract_version": action_contract_version,
        "max_retries_per_test": max_retries,
        "scenario_count": scenario_count,
        "attempt_count": len(attempts),
        "first_attempt_success_rate": first / scenario_count,
        "success_after_retry_rate": retry / scenario_count,
        "persistent_failure_rate": failed / scenario_count,
        "overall_success_rate": (first + retry) / scenario_count,
        "nominal_scenario_count": len(nominal_rows),
        # Acceptance uses first-attempt success only.  Retry recovery remains
        # visible as a separate diagnostic and can never raise this gate.
        "nominal_first_attempt_success_rate": (
            nominal_first_attempt_successes / len(nominal_rows) if nominal_rows else None
        ),
        "nominal_success_after_retry_rate": (
            nominal_retry_successes / len(nominal_rows) if nominal_rows else None
        ),
        "nominal_persistent_failure_rate": (
            nominal_persistent_failures / len(nominal_rows) if nominal_rows else None
        ),
        # Retained for report compatibility.  This is explicitly the recovered
        # success rate after bounded retries, not the acceptance-gate value.
        "nominal_empty_world_success_rate": (
            (nominal_first_attempt_successes + nominal_retry_successes) / len(nominal_rows)
            if nominal_rows
            else None
        ),
        "collision_rate": collision_failures / scenario_count,
        "timeout_or_insufficient_progress_rate": timeout_failures / scenario_count,
        "boundary_failure_rate": boundary_failures / scenario_count,
        "invalid_state_rate": invalid_failures / scenario_count,
        "average_time_to_goal_s": fmean(successful_times) if successful_times else None,
        "average_final_distance_m": fmean(final_distances),
        "average_reward": fmean(float(row["Reward"]) for row in scenarios),
        "average_path_length_m": fmean(float(row["Path Length"]) for row in scenarios),
        "average_path_efficiency": fmean(float(row["Path Efficiency"]) for row in scenarios),
        "average_episode_duration_s": fmean(float(row["Episode Duration"]) for row in scenarios),
        "scenarios": scenarios,
    }


def write_evaluation_artifacts(
    attempts: list[AttemptRecord],
    checkpoint: str,
    max_retries: int,
    output_dir: str | Path,
    action_contract_version: str,
) -> dict[str, object]:
    """Write required summary, attempts, failures, and scenario CSV artifacts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize_attempts(
        attempts, checkpoint, max_retries, action_contract_version
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    attempt_fields = list(asdict(attempts[0]).keys())
    with (output / "attempts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=attempt_fields)
        writer.writeheader()
        writer.writerows(asdict(record) for record in attempts)
    with (output / "failures.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=attempt_fields)
        writer.writeheader()
        writer.writerows(asdict(record) for record in attempts if not record.passed)

    rows = list(summary["scenarios"])
    with (output / "scenario_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary
