"""Verify AMR4WD Gym task metadata without starting Isaac Sim.

This static readiness gate proves that importing ``src.isaac_lab`` registers
the task ID, Gym can resolve its specification, and every declared string entry
point names a class present in checked-in source. It does not claim that
``gym.make`` or PhysX ran; runtime proof remains the job of
``verify_isaac_lab_direct_task.py`` on the Isaac PC.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import gymnasium as gym


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.isaac_lab import (  # noqa: E402
    AMR4WD_ENV_CFG_ENTRY_POINT,
    AMR4WD_ENV_ENTRY_POINT,
    AMR4WD_RSL_RL_CFG_ENTRY_POINT,
    AMR4WD_TASK_ID,
)


def _entry_point_source(entry_point: str) -> tuple[Path, str]:
    """Resolve a project-local ``module:attribute`` string without importing it."""

    try:
        module_name, attribute_name = entry_point.split(":", maxsplit=1)
    except ValueError as error:
        raise ValueError(f"Invalid entry-point string: {entry_point!r}") from error
    module_path = ROOT.joinpath(*module_name.split(".")).with_suffix(".py")
    if not module_path.is_file():
        raise FileNotFoundError(f"Entry-point module source missing: {module_path}")
    return module_path, attribute_name


def _declares_class(entry_point: str) -> tuple[Path, bool]:
    """Check class declaration through AST so Isaac-only imports stay unloaded."""

    module_path, attribute_name = _entry_point_source(entry_point)
    syntax_tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    class_names = {node.name for node in syntax_tree.body if isinstance(node, ast.ClassDef)}
    return module_path, attribute_name in class_names


def build_report() -> dict[str, object]:
    """Return fail-closed static registration evidence."""

    spec = gym.spec(AMR4WD_TASK_ID)
    expected_kwargs = {
        "env_cfg_entry_point": AMR4WD_ENV_CFG_ENTRY_POINT,
        "rsl_rl_cfg_entry_point": AMR4WD_RSL_RL_CFG_ENTRY_POINT,
    }
    entry_points = {"environment": AMR4WD_ENV_ENTRY_POINT, **expected_kwargs}
    source_checks: dict[str, dict[str, object]] = {}
    for name, entry_point in entry_points.items():
        module_path, class_declared = _declares_class(entry_point)
        source_checks[name] = {
            "entry_point": entry_point,
            "source_path": str(module_path.resolve()),
            "class_declared": class_declared,
        }

    checks = {
        "task_registered": AMR4WD_TASK_ID in gym.registry,
        "environment_entry_point_matches": spec.entry_point == AMR4WD_ENV_ENTRY_POINT,
        "environment_config_entry_point_matches": (
            spec.kwargs.get("env_cfg_entry_point") == AMR4WD_ENV_CFG_ENTRY_POINT
        ),
        "rsl_rl_config_entry_point_matches": (
            spec.kwargs.get("rsl_rl_cfg_entry_point") == AMR4WD_RSL_RL_CFG_ENTRY_POINT
        ),
        "gym_checker_disabled": spec.disable_env_checker is True,
        "all_entry_point_classes_declared": all(
            bool(value["class_declared"]) for value in source_checks.values()
        ),
    }
    return {
        "schema_version": 1,
        "task_id": AMR4WD_TASK_ID,
        "registration_style": "Isaac Lab 2.3.2 string entry points",
        "gym_spec": {
            "entry_point": spec.entry_point,
            "kwargs": dict(spec.kwargs),
            "disable_env_checker": spec.disable_env_checker,
        },
        "entry_point_source_checks": source_checks,
        "checks": checks,
        "static_registration_ready": all(checks.values()),
        "gym_make_runtime_executed": False,
        "runtime_evidence_required": "scripts/verify_isaac_lab_direct_task.py",
    }


def main() -> None:
    """Write JSON evidence and fail when registry metadata is incomplete."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/verification/task_registration.json"),
    )
    args = parser.parse_args()
    report = build_report()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["static_registration_ready"]:
        failed = [name for name, passed in report["checks"].items() if not passed]
        raise RuntimeError(f"AMR4WD task registration checks failed: {failed}")
    print(f"TASK_REGISTRATION_PASS={output}")


if __name__ == "__main__":
    main()
