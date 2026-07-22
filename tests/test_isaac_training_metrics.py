"""Local tests for auditable Isaac/RSL-RL training evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.isaac_lab.training_metrics import (
    REQUIRED_PPO_METRICS,
    ScalarPoint,
    build_training_evidence_report,
    inventory_checkpoints,
    normalize_scalar_series,
    resolve_required_metrics,
    write_training_evidence_report,
)


def _point(step: int, value: float, wall_time: float | None = None) -> ScalarPoint:
    return ScalarPoint(float(step if wall_time is None else wall_time), step, value)


def _complete_series() -> dict[str, list[ScalarPoint]]:
    """One real tag for every canonical requirement except derived failure."""

    return {
        "Train/mean_reward": [_point(10, 8.0)],
        "Episode_Termination/success": [_point(10, 0.75)],
        "Episode_Metric/time_to_goal_s": [_point(10, 7.5)],
        "Episode_Termination/timeout": [_point(10, 0.10)],
        "Episode_Termination/collision": [_point(10, 0.05)],
        "Episode_Termination/boundary": [_point(10, 0.03)],
        "Episode_Termination/invalid_state": [_point(10, 0.02)],
        "Episode_Metric/final_distance_m": [_point(10, 0.22)],
        "Episode_Metric/path_efficiency": [_point(10, 0.81)],
        "Loss/surrogate": [_point(10, -0.02)],
        "Loss/value_function": [_point(10, 0.3)],
        "Loss/entropy": [_point(10, 0.4)],
        "Loss/approx_kl": [_point(10, 0.009)],
        "Perf/total_fps": [_point(10, 12_345.0)],
    }


def test_normalization_sorts_and_newest_duplicate_wins() -> None:
    series = {
        "Train/mean_reward": [
            _point(2, 2.0, 20.0),
            _point(1, 1.0, 10.0),
            _point(2, 3.0, 30.0),
        ]
    }
    normalized = normalize_scalar_series(series)
    assert [point.step for point in normalized["Train/mean_reward"]] == [1, 2]
    assert normalized["Train/mean_reward"][-1].value == 3.0


@pytest.mark.parametrize(
    "point, message",
    [
        (ScalarPoint(0.0, -1, 1.0), "negative"),
        (ScalarPoint(0.0, 1, float("nan")), "finite"),
    ],
)
def test_normalization_rejects_invalid_scalar_points(point: ScalarPoint, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_scalar_series({"tag": [point]})


def test_required_metrics_resolve_aliases_and_complete_failure_sum() -> None:
    resolved, missing = resolve_required_metrics(_complete_series())
    assert not missing
    assert set(resolved) == set(REQUIRED_PPO_METRICS)
    assert resolved["kl_divergence"]["source_tag"] == "Loss/approx_kl"
    assert resolved["failure_rate"]["latest_value"] == pytest.approx(0.20)
    assert str(resolved["failure_rate"]["source_tag"]).startswith("derived:")


def test_failure_is_not_derived_from_incomplete_components() -> None:
    series = _complete_series()
    del series["Episode_Termination/invalid_state"]
    resolved, missing = resolve_required_metrics(series)
    assert "failure_rate" not in resolved
    assert "failure_rate" in missing


def test_missing_metrics_remain_explicit_not_zero_filled() -> None:
    resolved, missing = resolve_required_metrics(
        {"Train/mean_reward": [_point(4, -1.0)]}
    )
    assert resolved["mean_reward"]["latest_value"] == -1.0
    assert "actor_loss" in missing
    assert "actor_loss" not in resolved


def test_checkpoint_inventory_hashes_and_converts_iteration_to_steps(tmp_path: Path) -> None:
    periodic = tmp_path / "model_50.pt"
    final = tmp_path / "model_final.pt"
    best = tmp_path / "best_model.pt"
    periodic.write_bytes(b"periodic")
    final.write_bytes(b"final")
    best.write_bytes(b"best")

    inventory = inventory_checkpoints(
        [tmp_path], num_envs=32, steps_per_env_per_iteration=48
    )
    assert inventory["periodic_count"] == 1
    assert inventory["has_final"] is True
    assert inventory["has_best"] is True
    assert inventory["missing_required_types"] == []
    periodic_record = next(
        record for record in inventory["records"] if record["kind"] == "periodic"
    )
    assert periodic_record["iteration"] == 50
    assert periodic_record["environment_steps"] == 50 * 32 * 48
    assert len(str(periodic_record["sha256"])) == 64


def test_training_report_records_seed_steps_metrics_and_checkpoint_gaps(tmp_path: Path) -> None:
    (tmp_path / "model_50.pt").write_bytes(b"periodic")
    report = build_training_evidence_report(
        scalar_series=_complete_series(),
        checkpoint_roots=[tmp_path],
        seed=20260716,
        num_envs=32,
        steps_per_env_per_iteration=48,
        requested_iterations=1600,
        action_contract_version="amr4wd_body_twist_v1",
    )
    assert report["seed"] == 20260716
    assert report["requested_environment_steps"] == 32 * 48 * 1600
    assert report["latest_logged_step"] == 10
    assert report["latest_logged_iteration"] == 10
    assert report["completed_iterations_from_logs"] == 11
    assert report["completed_environment_steps_from_logs"] == 32 * 48 * 11
    assert report["all_required_metrics_present"] is True
    assert report["all_required_checkpoint_types_present"] is False
    assert report["checkpoints"]["missing_required_types"] == ["final", "best"]
    assert report["action_contract_version"] == "amr4wd_body_twist_v1"


def test_training_report_atomic_writer(tmp_path: Path) -> None:
    output = tmp_path / "training_metrics.json"
    report = {"seed": 7, "missing_required_metrics": ["kl_divergence"]}
    write_training_evidence_report(report, output)
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not output.with_suffix(".json.tmp").exists()


def test_zero_based_final_event_step_counts_all_requested_iterations(tmp_path: Path) -> None:
    series = {
        tag: [ScalarPoint(wall_time=1.0, step=399, value=points[0].value)]
        for tag, points in _complete_series().items()
    }
    (tmp_path / "model_50.pt").write_bytes(b"periodic")
    (tmp_path / "model_final.pt").write_bytes(b"final")
    (tmp_path / "best_model.pt").write_bytes(b"best")

    report = build_training_evidence_report(
        scalar_series=series,
        checkpoint_roots=[tmp_path],
        seed=7,
        num_envs=16,
        steps_per_env_per_iteration=48,
        requested_iterations=400,
    )

    assert report["latest_logged_step"] == 399
    assert report["completed_iterations_from_logs"] == 400
    assert report["completed_environment_steps_from_logs"] == 16 * 48 * 400
    assert report["requested_environment_steps"] == 16 * 48 * 400
