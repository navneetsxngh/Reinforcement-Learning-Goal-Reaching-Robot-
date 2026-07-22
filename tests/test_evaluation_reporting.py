"""Pure local tests for bounded retry accounting and evaluation artifacts."""

from __future__ import annotations

import csv
import json

import pytest

from src.isaac_lab.evaluation_reporting import (
    FINAL_RESULT_FAILED,
    FINAL_RESULT_FIRST,
    FINAL_RESULT_RETRY,
    AttemptRecord,
    final_result,
    should_retry,
    summarize_attempts,
    write_evaluation_artifacts,
)


ACTION_CONTRACT_VERSION = "amr4wd_body_twist_v1"


def _record(
    *, scenario: str = "case", seed: int = 1, attempt: int = 1, passed: bool = False
) -> AttemptRecord:
    return AttemptRecord(
        scenario=scenario,
        seed=seed,
        category="nominal",
        attempt=attempt,
        retry=attempt - 1,
        passed=passed,
        failure_reason="" if passed else "timeout",
        time_to_goal_s=2.5 if passed else None,
        final_distance_m=0.1 if passed else 1.5,
        reward=4.0 if passed else -2.0,
        steps=25,
        path_length_m=2.2,
        path_efficiency=0.8,
        episode_duration_s=2.5,
    )


def test_retry_limit_allows_exactly_initial_attempt_plus_three_retries() -> None:
    records: list[AttemptRecord] = []
    for attempt in range(1, 5):
        records.append(_record(attempt=attempt))
        assert should_retry(records, 3) is (attempt < 4)
    assert len(records) == 4


def test_success_stops_retry_and_classifies_first_or_recovered() -> None:
    first = [_record(passed=True)]
    recovered = [_record(), _record(attempt=2, passed=True)]
    assert not should_retry(first, 3)
    assert not should_retry(recovered, 3)
    assert final_result(first) == FINAL_RESULT_FIRST
    assert final_result(recovered) == FINAL_RESULT_RETRY
    assert final_result([_record(), _record(attempt=2)]) == FINAL_RESULT_FAILED


def test_invalid_retry_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        should_retry([_record()], -1)
    with pytest.raises(ValueError, match="at least one"):
        final_result([])
    with pytest.raises(ValueError, match="consecutive"):
        final_result([_record(attempt=2)])


def test_summary_rates_and_required_final_columns() -> None:
    attempts = [
        _record(scenario="first", seed=10, passed=True),
        _record(scenario="retry", seed=11),
        _record(scenario="retry", seed=11, attempt=2, passed=True),
        _record(scenario="failed", seed=12),
        _record(scenario="failed", seed=12, attempt=2),
        _record(scenario="failed", seed=12, attempt=3),
        _record(scenario="failed", seed=12, attempt=4),
    ]
    summary = summarize_attempts(attempts, "model.pt", 3, ACTION_CONTRACT_VERSION)
    assert summary["first_attempt_success_rate"] == pytest.approx(1 / 3)
    assert summary["success_after_retry_rate"] == pytest.approx(1 / 3)
    assert summary["persistent_failure_rate"] == pytest.approx(1 / 3)
    assert summary["overall_success_rate"] == pytest.approx(2 / 3)
    assert summary["nominal_first_attempt_success_rate"] == pytest.approx(1 / 3)
    assert summary["nominal_success_after_retry_rate"] == pytest.approx(1 / 3)
    assert summary["nominal_persistent_failure_rate"] == pytest.approx(1 / 3)
    assert summary["nominal_empty_world_success_rate"] == pytest.approx(2 / 3)
    assert summary["average_path_efficiency"] == pytest.approx(0.8)
    assert summary["checkpoint_sha256"] is None
    assert summary["action_contract_version"] == ACTION_CONTRACT_VERSION
    required = {
        "Scenario",
        "Seed",
        "Attempts",
        "Retries",
        "Result",
        "Failure Reason",
        "Time to Goal",
        "Final Distance",
    }
    assert required <= set(summary["scenarios"][0])


def test_artifact_writer_emits_all_required_files(tmp_path) -> None:
    attempts = [_record(), _record(attempt=2, passed=True)]
    summary = write_evaluation_artifacts(
        attempts, "model.pt", 3, tmp_path, ACTION_CONTRACT_VERSION
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        "summary.json",
        "attempts.csv",
        "failures.csv",
        "scenario_metrics.csv",
    }
    assert json.loads((tmp_path / "summary.json").read_text())["attempt_count"] == 2
    with (tmp_path / "attempts.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with (tmp_path / "failures.csv").open(newline="", encoding="utf-8") as stream:
        failures = list(csv.DictReader(stream))
    assert len(failures) == 1
    assert failures[0]["failure_reason"] == "timeout"
    assert summary["scenarios"][0]["Result"] == FINAL_RESULT_RETRY


def test_nominal_first_attempt_gate_does_not_count_retry_recovery() -> None:
    attempts = [
        _record(scenario="first", seed=20, passed=True),
        _record(scenario="recovered", seed=21),
        _record(scenario="recovered", seed=21, attempt=2, passed=True),
    ]

    summary = summarize_attempts(attempts, "model.pt", 3, ACTION_CONTRACT_VERSION)

    assert summary["nominal_first_attempt_success_rate"] == pytest.approx(0.5)
    assert summary["nominal_success_after_retry_rate"] == pytest.approx(0.5)
    assert summary["nominal_persistent_failure_rate"] == pytest.approx(0.0)
    assert summary["nominal_empty_world_success_rate"] == pytest.approx(1.0)
