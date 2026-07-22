"""Select best Isaac checkpoint by first-attempt nominal success, distance, then time."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    POLICY_CONTRACT_SIDECAR_FILENAME,
    validate_checkpoint_policy_contract,
)
from src.isaac_lab.training_metrics import (
    ScalarPoint,
    build_training_evidence_report,
    read_tensorboard_scalars,
    sha256_file,
    write_training_evidence_report,
)


def score(summary: dict[str, object]) -> tuple[float, float, float]:
    """Higher tuple wins; retry recovery never improves checkpoint rank."""
    success_value = summary.get("nominal_first_attempt_success_rate")
    if success_value is None:
        raise ValueError("summary lacks nominal_first_attempt_success_rate")
    success = float(success_value)
    distance = float(summary["average_final_distance_m"])
    time_value = summary.get("average_time_to_goal_s")
    time_to_goal = float(time_value) if time_value is not None else float("inf")
    return success, -distance, -time_to_goal


def select_best(summaries: list[Path]) -> tuple[Path, dict[str, object]]:
    """Return checkpoint path and summary for strongest completed validation."""
    candidates: list[tuple[tuple[float, float, float], Path, dict[str, object]]] = []
    for summary_path in summaries:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint = Path(str(data["checkpoint"]))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint referenced by {summary_path} is missing: {checkpoint}")
        validate_checkpoint_policy_contract(checkpoint)
        if data.get("action_contract_version") != ACTION_CONTRACT_VERSION:
            raise ValueError(
                f"Evaluation summary action contract mismatch: {summary_path}"
            )
        candidates.append((score(data), checkpoint, data))
    if not candidates:
        raise ValueError("no evaluation summaries supplied")
    _, checkpoint, summary = max(candidates, key=lambda item: item[0])
    return checkpoint, summary


def copy_checkpoint_with_contract(checkpoint: Path, output: Path) -> tuple[Path, dict[str, object]]:
    """Copy selected checkpoint and mandatory versioned sidecar as one artifact pair."""
    validate_checkpoint_policy_contract(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, output)
    source_sidecar = checkpoint.parent / POLICY_CONTRACT_SIDECAR_FILENAME
    output_sidecar = output.parent / POLICY_CONTRACT_SIDECAR_FILENAME
    shutil.copy2(source_sidecar, output_sidecar)
    return output_sidecar, validate_checkpoint_policy_contract(output)


def rebuild_selected_training_evidence(
    source_checkpoint: Path,
    selected_checkpoint: Path,
    scalar_series: Mapping[str, Sequence[ScalarPoint]] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Rebuild evidence from selected run and bind it to copied best checkpoint.

    TensorBoard events remain source of metric truth.  Checkpoint inventory spans
    source run plus copied best model, so periodic/final/best proof is complete.
    ``scalar_series`` exists only for deterministic local unit tests.
    """
    source_checkpoint = source_checkpoint.resolve()
    selected_checkpoint = selected_checkpoint.resolve()
    validate_checkpoint_policy_contract(source_checkpoint)
    validate_checkpoint_policy_contract(selected_checkpoint)
    run_dir = source_checkpoint.parent
    training_summary_path = run_dir / "training_summary.json"
    if not training_summary_path.is_file():
        raise FileNotFoundError(
            f"Selected run training summary missing: {training_summary_path}"
        )
    training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
    if not isinstance(training_summary, dict):
        raise ValueError(f"Expected JSON object: {training_summary_path}")
    if training_summary.get("action_contract_version") != ACTION_CONTRACT_VERSION:
        raise ValueError("Selected run training summary action contract mismatch")

    series = read_tensorboard_scalars(run_dir) if scalar_series is None else scalar_series
    evidence = build_training_evidence_report(
        scalar_series=series,
        checkpoint_roots=[run_dir, selected_checkpoint],
        seed=int(training_summary["seed"]),
        num_envs=int(training_summary["num_envs"]),
        steps_per_env_per_iteration=int(training_summary["steps_per_env_per_iteration"]),
        requested_iterations=int(training_summary["max_iterations"]),
        action_contract_version=ACTION_CONTRACT_VERSION,
    )
    evidence.update(
        {
            "selected_source_checkpoint": str(source_checkpoint),
            "selected_source_checkpoint_sha256": sha256_file(source_checkpoint),
            "selected_checkpoint": str(selected_checkpoint),
            "selected_checkpoint_sha256": sha256_file(selected_checkpoint),
        }
    )
    if not evidence["all_required_checkpoint_types_present"]:
        missing = evidence["checkpoints"]["missing_required_types"]
        raise RuntimeError(f"Selected run checkpoint inventory incomplete: {missing}")

    # Keep evidence with original run and beside deployable best checkpoint.
    source_evidence_path = run_dir / "training_evidence.json"
    selected_evidence_path = selected_checkpoint.parent / "training_evidence.json"
    write_training_evidence_report(evidence, source_evidence_path)
    write_training_evidence_report(evidence, selected_evidence_path)
    return selected_evidence_path, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/isaac_lab/best_model.pt"))
    parser.add_argument(
        "--metadata", type=Path, default=Path("reports/best_isaac_checkpoint.json")
    )
    args = parser.parse_args()
    checkpoint, summary = select_best(args.summaries)
    selected_checkpoint = args.output.resolve()
    output_sidecar, copied_contract = copy_checkpoint_with_contract(
        checkpoint, selected_checkpoint
    )
    training_evidence_path, training_evidence = rebuild_selected_training_evidence(
        checkpoint, selected_checkpoint
    )
    result = {
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "source_checkpoint": str(checkpoint.resolve()),
        "best_checkpoint": str(selected_checkpoint),
        "best_checkpoint_sha256": training_evidence["selected_checkpoint_sha256"],
        "best_checkpoint_policy_contract": str(output_sidecar.resolve()),
        "training_evidence": str(training_evidence_path.resolve()),
        "checkpoint_policy_contract": copied_contract,
        "selection_score": list(score(summary)),
        "validation_summary": summary,
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
