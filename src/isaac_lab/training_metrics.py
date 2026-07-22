"""Collect auditable PPO training metrics and checkpoint evidence.

This module is deliberately independent from Isaac Lab so local tests can verify
the reporting contract.  On an Isaac workstation, :func:`read_tensorboard_scalars`
loads real event files through TensorBoard.  Missing tags remain visible; they are
never replaced with fabricated zeroes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ScalarPoint:
    """One TensorBoard scalar sample."""

    wall_time: float
    step: int
    value: float


# First tag in each tuple has priority.  Aliases cover RSL-RL release naming
# differences without silently renaming unrelated values.
REQUIRED_PPO_METRICS: dict[str, tuple[str, ...]] = {
    "mean_reward": ("Train/mean_reward", "Episode/mean_reward"),
    "success_rate": ("Episode_Termination/success", "Episode/success_rate"),
    "mean_time_to_goal_s": (
        "Episode_Metric/time_to_goal_s",
        "Episode/time_to_goal_s",
    ),
    "timeout_rate": ("Episode_Termination/timeout", "Episode/timeout_rate"),
    "failure_rate": ("Episode_Termination/failure", "Episode/failure_rate"),
    "mean_final_distance_m": (
        "Episode_Metric/final_distance_m",
        "Episode/final_distance_m",
    ),
    "mean_path_efficiency": (
        "Episode_Metric/path_efficiency",
        "Episode/path_efficiency",
    ),
    "actor_loss": ("Loss/surrogate", "Loss/policy", "Loss/actor"),
    "critic_loss": ("Loss/value_function", "Loss/value", "Loss/critic"),
    "entropy": ("Loss/entropy", "Policy/entropy"),
    "kl_divergence": ("Loss/kl", "Loss/approx_kl", "Policy/kl", "Train/mean_kl"),
    "fps": ("Perf/total_fps", "Perf/fps"),
}

_FAILURE_COMPONENT_TAGS = (
    "Episode_Termination/collision",
    "Episode_Termination/boundary",
    "Episode_Termination/timeout",
    "Episode_Termination/invalid_state",
)
_PERIODIC_PATTERN = re.compile(r"^model_(\d+)\.pt$")


def _finite_point(point: ScalarPoint) -> ScalarPoint:
    if point.step < 0:
        raise ValueError("scalar step cannot be negative")
    if not math.isfinite(point.wall_time) or not math.isfinite(point.value):
        raise ValueError("scalar values and wall time must be finite")
    return point


def normalize_scalar_series(
    series: Mapping[str, Sequence[ScalarPoint]],
) -> dict[str, list[ScalarPoint]]:
    """Validate, sort, and de-duplicate scalar samples by ``(tag, step)``.

    When event files overlap after resumed training, the newest wall-time sample
    wins for a duplicate step.
    """

    normalized: dict[str, list[ScalarPoint]] = {}
    for tag, points in series.items():
        if not isinstance(tag, str) or not tag:
            raise ValueError("scalar tag must be a non-empty string")
        by_step: dict[int, ScalarPoint] = {}
        for point in points:
            checked = _finite_point(point)
            current = by_step.get(checked.step)
            if current is None or checked.wall_time >= current.wall_time:
                by_step[checked.step] = checked
        normalized[tag] = [by_step[step] for step in sorted(by_step)]
    return normalized


def read_tensorboard_scalars(log_dir: str | Path) -> dict[str, list[ScalarPoint]]:
    """Load every scalar from TensorBoard event files below ``log_dir``.

    TensorBoard is imported lazily so repository utilities remain importable on
    machines without training dependencies.
    """

    root = Path(log_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"TensorBoard log directory not found: {root}")
    event_files = sorted(root.rglob("events.out.tfevents.*"))
    if not event_files:
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as error:  # pragma: no cover - depends on deployment environment
        raise RuntimeError("tensorboard is required to read event files") from error

    combined: dict[str, list[ScalarPoint]] = {}
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            combined.setdefault(tag, []).extend(
                ScalarPoint(float(event.wall_time), int(event.step), float(event.value))
                for event in accumulator.Scalars(tag)
            )
    return normalize_scalar_series(combined)


def resolve_required_metrics(
    scalar_series: Mapping[str, Sequence[ScalarPoint]],
) -> tuple[dict[str, dict[str, int | float | str]], list[str]]:
    """Resolve canonical metric names and return explicit missing-metric list."""

    normalized = normalize_scalar_series(scalar_series)
    resolved: dict[str, dict[str, int | float | str]] = {}
    for metric, aliases in REQUIRED_PPO_METRICS.items():
        source_tag = next((tag for tag in aliases if normalized.get(tag)), None)
        if source_tag is None:
            continue
        points = normalized[source_tag]
        latest = points[-1]
        resolved[metric] = {
            "source_tag": source_tag,
            "latest_step": latest.step,
            "latest_value": latest.value,
            "sample_count": len(points),
        }

    # Current AMR environment emits mutually exclusive terminal components.  A
    # failure rate may be derived only when every component exists at one common
    # step; partial sums would under-report failures.
    if "failure_rate" not in resolved and all(normalized.get(tag) for tag in _FAILURE_COMPONENT_TAGS):
        common_steps = set(point.step for point in normalized[_FAILURE_COMPONENT_TAGS[0]])
        for tag in _FAILURE_COMPONENT_TAGS[1:]:
            common_steps.intersection_update(point.step for point in normalized[tag])
        if common_steps:
            step = max(common_steps)
            values = {
                tag: next(point.value for point in normalized[tag] if point.step == step)
                for tag in _FAILURE_COMPONENT_TAGS
            }
            resolved["failure_rate"] = {
                "source_tag": "derived:collision+boundary+timeout+invalid_state",
                "latest_step": step,
                "latest_value": min(1.0, sum(values.values())),
                "sample_count": min(len(normalized[tag]) for tag in _FAILURE_COMPONENT_TAGS),
            }

    missing = sorted(set(REQUIRED_PPO_METRICS).difference(resolved))
    return resolved, missing


def sha256_file(path: str | Path) -> str:
    """Return SHA-256 for one checkpoint without loading executable contents."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_checkpoints(
    roots: Iterable[str | Path], *, num_envs: int, steps_per_env_per_iteration: int
) -> dict[str, object]:
    """Inventory periodic, final, and best RSL-RL checkpoints with hashes."""

    if num_envs <= 0 or steps_per_env_per_iteration <= 0:
        raise ValueError("num_envs and steps_per_env_per_iteration must be positive")
    checkpoint_paths: set[Path] = set()
    for root_value in roots:
        root = Path(root_value)
        if root.is_file() and root.suffix == ".pt":
            checkpoint_paths.add(root.resolve())
        elif root.is_dir():
            checkpoint_paths.update(path.resolve() for path in root.rglob("*.pt"))

    records: list[dict[str, object]] = []
    for path in sorted(checkpoint_paths, key=str):
        periodic_match = _PERIODIC_PATTERN.match(path.name)
        if path.name == "model_final.pt":
            kind = "final"
            iteration = None
        elif path.name == "best_model.pt" or "best" in path.stem.lower():
            kind = "best"
            iteration = None
        elif periodic_match:
            kind = "periodic"
            iteration = int(periodic_match.group(1))
        else:
            kind = "other"
            iteration = None
        records.append(
            {
                "path": str(path),
                "kind": kind,
                "iteration": iteration,
                "environment_steps": (
                    iteration * num_envs * steps_per_env_per_iteration
                    if iteration is not None
                    else None
                ),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    kinds = {str(record["kind"]) for record in records}
    return {
        "records": records,
        "periodic_count": sum(record["kind"] == "periodic" for record in records),
        "has_final": "final" in kinds,
        "has_best": "best" in kinds,
        "missing_required_types": [
            kind for kind in ("periodic", "final", "best") if kind not in kinds
        ],
    }


def build_training_evidence_report(
    *,
    scalar_series: Mapping[str, Sequence[ScalarPoint]],
    checkpoint_roots: Iterable[str | Path],
    seed: int,
    num_envs: int,
    steps_per_env_per_iteration: int,
    requested_iterations: int,
    action_contract_version: str | None = None,
) -> dict[str, object]:
    """Build machine-readable proof for required training metrics and outputs."""

    if requested_iterations <= 0:
        raise ValueError("requested_iterations must be positive")
    metrics, missing_metrics = resolve_required_metrics(scalar_series)
    latest_iteration = max(
        (int(metric["latest_step"]) for metric in metrics.values()), default=-1
    )
    checkpoints = inventory_checkpoints(
        checkpoint_roots,
        num_envs=num_envs,
        steps_per_env_per_iteration=steps_per_env_per_iteration,
    )
    requested_steps = num_envs * steps_per_env_per_iteration * requested_iterations
    # RSL-RL TensorBoard iteration indices start at zero.  A scalar at step 0
    # proves one completed rollout/update; step N proves N + 1 iterations.
    completed_iterations = latest_iteration + 1
    completed_steps = num_envs * steps_per_env_per_iteration * completed_iterations
    report: dict[str, object] = {
        "schema_version": 1,
        "seed": int(seed),
        "num_envs": num_envs,
        "steps_per_env_per_iteration": steps_per_env_per_iteration,
        "requested_iterations": requested_iterations,
        "requested_environment_steps": requested_steps,
        "latest_logged_step": latest_iteration,
        # Backward-compatible alias; this is a zero-based TensorBoard step,
        # not a one-based count of completed iterations.
        "latest_logged_iteration": latest_iteration,
        "completed_iterations_from_logs": completed_iterations,
        "completed_environment_steps_from_logs": completed_steps,
        "metrics": metrics,
        "missing_required_metrics": missing_metrics,
        "all_required_metrics_present": not missing_metrics,
        "checkpoints": checkpoints,
        "all_required_checkpoint_types_present": not checkpoints["missing_required_types"],
    }
    if action_contract_version is not None:
        if not action_contract_version.strip():
            raise ValueError("action_contract_version cannot be empty")
        report["action_contract_version"] = action_contract_version
    return report


def write_training_evidence_report(report: Mapping[str, object], output: str | Path) -> None:
    """Write report atomically enough for post-run automation."""

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(report), indent=2), encoding="utf-8")
    temporary.replace(destination)


def scalar_series_as_dict(
    scalar_series: Mapping[str, Sequence[ScalarPoint]],
) -> dict[str, list[dict[str, int | float]]]:
    """Return JSON-safe scalar history for optional detailed archival."""

    return {
        tag: [asdict(point) for point in points]
        for tag, points in normalize_scalar_series(scalar_series).items()
    }
