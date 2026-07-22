"""Source-level gates for bounded autonomous Isaac improvement workflow."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "auto_improve_isaac.py"


def _source() -> str:
    source = SCRIPT.read_text(encoding="utf-8")
    ast.parse(source)
    return source


def test_auto_improve_separates_navigation_failure_from_process_error() -> None:
    source = _source()
    assert "PPO training batch; no evaluation-time weight updates" in source
    assert "process_retries" in source
    assert "last_return_code" in source
    assert 'state["status"] = "failed"' in source


def test_auto_improve_compares_same_seed_before_promotion() -> None:
    source = _source()
    assert "shared_seed" in source
    assert "baseline_score" in source
    assert "candidate_score" in source
    assert "candidate_score > baseline_score" in source
    assert "minimum_nominal_success" in source


def test_auto_improve_preserves_best_and_contract() -> None:
    source = _source()
    assert 'archive / "best_model.pt"' in source
    assert 'source_sidecar = candidate.parent / "policy_contract.json"' in source
    assert "shutil.copy2(candidate, BEST_CHECKPOINT)" in source
    assert "initial_best_sha256" in source
    assert "final_best_sha256" in source


def test_auto_improve_starts_new_viewer_after_cycles() -> None:
    source = _source()
    assert '"scripts\\\\view_isaac_lab_goal.py"' in source
    assert 'state["status"] = "viewer_running"' in source
    assert "viewer_obstacle_mode" in source


def test_controller_never_kills_its_own_isaac_python_process() -> None:
    """Isaac bundled python may itself be kit.exe; cleanup belongs to launcher."""
    source = _source()
    assert 'taskkill", "/F", "/IM", "kit.exe"' not in source
