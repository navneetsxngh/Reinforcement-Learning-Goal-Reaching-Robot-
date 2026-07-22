"""Tests for validation-success checkpoint selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.select_best_isaac_checkpoint import (
    copy_checkpoint_with_contract,
    rebuild_selected_training_evidence,
    score,
    select_best,
)
from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    validate_checkpoint_policy_contract,
    write_policy_contract_sidecar,
)
from src.isaac_lab.training_metrics import REQUIRED_PPO_METRICS, ScalarPoint


def _summary(path: Path, checkpoint: Path, success: float, distance: float, time: float) -> Path:
    path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "action_contract_version": ACTION_CONTRACT_VERSION,
                "nominal_first_attempt_success_rate": success,
                "overall_success_rate": success,
                "average_final_distance_m": distance,
                "average_time_to_goal_s": time,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_score_prioritizes_success_then_distance_then_time() -> None:
    assert score(
        {
            "nominal_first_attempt_success_rate": 0.9,
            "average_final_distance_m": 0.2,
            "average_time_to_goal_s": 4.0,
        }
    ) > score(
        {
            "nominal_first_attempt_success_rate": 0.8,
            "average_final_distance_m": 0.1,
            "average_time_to_goal_s": 2.0,
        }
    )


def test_select_best_uses_validation_success(tmp_path: Path) -> None:
    weak = tmp_path / "weak.pt"
    strong = tmp_path / "strong.pt"
    weak.write_bytes(b"weak")
    strong.write_bytes(b"strong")
    write_policy_contract_sidecar(tmp_path)
    summaries = [
        _summary(tmp_path / "weak.json", weak, 0.7, 0.8, 8.0),
        _summary(tmp_path / "strong.json", strong, 0.95, 0.2, 5.0),
    ]
    checkpoint, _ = select_best(summaries)
    assert checkpoint == strong


def test_select_best_rejects_missing_checkpoint(tmp_path: Path) -> None:
    summary = _summary(tmp_path / "missing.json", tmp_path / "missing.pt", 1.0, 0.1, 1.0)
    with pytest.raises(FileNotFoundError):
        select_best([summary])


def test_select_best_rejects_checkpoint_without_contract(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "legacy"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "model.pt"
    checkpoint.write_bytes(b"legacy-effort-policy")
    summary = _summary(tmp_path / "legacy.json", checkpoint, 1.0, 0.1, 1.0)
    with pytest.raises(FileNotFoundError, match="policy contract missing"):
        select_best([summary])


def test_copy_checkpoint_preserves_required_contract_sidecar(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    checkpoint = source_dir / "model_100.pt"
    checkpoint.write_bytes(b"checkpoint")
    write_policy_contract_sidecar(source_dir)
    output = tmp_path / "selected" / "best_model.pt"

    sidecar, metadata = copy_checkpoint_with_contract(checkpoint, output)

    assert output.read_bytes() == b"checkpoint"
    assert sidecar.is_file()
    assert metadata["action_contract_version"] == ACTION_CONTRACT_VERSION
    assert validate_checkpoint_policy_contract(output)["action_contract_version"] == ACTION_CONTRACT_VERSION


def test_score_uses_first_attempt_nominal_success_not_recovered_success() -> None:
    assert score(
        {
            "overall_success_rate": 0.99,
            "nominal_first_attempt_success_rate": 0.80,
            "nominal_empty_world_success_rate": 0.99,
            "average_final_distance_m": 0.1,
            "average_time_to_goal_s": 2.0,
        }
    ) < score(
        {
            "overall_success_rate": 0.85,
            "nominal_first_attempt_success_rate": 0.95,
            "nominal_empty_world_success_rate": 0.95,
            "average_final_distance_m": 0.2,
            "average_time_to_goal_s": 3.0,
        }
    )


def test_score_rejects_summary_without_first_attempt_nominal_metric() -> None:
    with pytest.raises(ValueError, match="nominal_first_attempt_success_rate"):
        score(
            {
                "overall_success_rate": 1.0,
                "nominal_empty_world_success_rate": 1.0,
                "average_final_distance_m": 0.1,
                "average_time_to_goal_s": 1.0,
            }
        )


def test_rebuild_selected_training_evidence_includes_periodic_final_and_best(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    source = run_dir / "model_final.pt"
    source.write_bytes(b"final")
    (run_dir / "model_50.pt").write_bytes(b"periodic")
    write_policy_contract_sidecar(run_dir)
    (run_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "action_contract_version": ACTION_CONTRACT_VERSION,
                "seed": 7,
                "num_envs": 4,
                "steps_per_env_per_iteration": 48,
                "max_iterations": 1,
            }
        ),
        encoding="utf-8",
    )
    selected = tmp_path / "models" / "best_model.pt"
    copy_checkpoint_with_contract(source, selected)
    scalar_series = {
        aliases[0]: [ScalarPoint(wall_time=1.0, step=0, value=0.1)]
        for aliases in REQUIRED_PPO_METRICS.values()
    }

    evidence_path, evidence = rebuild_selected_training_evidence(
        source, selected, scalar_series
    )

    assert evidence_path == selected.parent / "training_evidence.json"
    assert (run_dir / "training_evidence.json").is_file()
    assert evidence["all_required_metrics_present"] is True
    assert evidence["all_required_checkpoint_types_present"] is True
    assert evidence["checkpoints"]["missing_required_types"] == []
    assert evidence["completed_iterations_from_logs"] == 1
    best_record = next(
        record for record in evidence["checkpoints"]["records"]
        if record["kind"] == "best"
    )
    assert best_record["path"] == str(selected.resolve())
    assert best_record["sha256"] == evidence["selected_checkpoint_sha256"]


def test_rebuild_selected_training_evidence_requires_training_summary(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "run"
    source_dir.mkdir()
    source = source_dir / "model_final.pt"
    source.write_bytes(b"final")
    write_policy_contract_sidecar(source_dir)
    selected = tmp_path / "models" / "best_model.pt"
    copy_checkpoint_with_contract(source, selected)

    with pytest.raises(FileNotFoundError, match="training summary missing"):
        rebuild_selected_training_evidence(source, selected, {})
