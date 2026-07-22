"""Pure-Python checks for Isaac Lab task registration metadata."""

from __future__ import annotations

import ast
from pathlib import Path

import gymnasium as gym

from scripts.verify_isaac_task_registration import build_report
from src.isaac_lab import (
    AMR4WD_ENV_CFG_ENTRY_POINT,
    AMR4WD_ENV_ENTRY_POINT,
    AMR4WD_RSL_RL_CFG_ENTRY_POINT,
    AMR4WD_TASK_ID,
    register_amr4wd_task,
)


ROOT = Path(__file__).resolve().parents[1]


def test_registration_source_is_parseable_without_isaac_installation():
    """Registration verifier must remain runnable on CPU-only development PCs."""

    script = ROOT / "scripts" / "verify_isaac_task_registration.py"
    ast.parse(script.read_text(encoding="utf-8"))


def test_canonical_task_spec_uses_isaac_232_string_entry_points():
    """Gym spec carries environment and RSL-RL config needed by --task tooling."""

    spec = gym.spec(AMR4WD_TASK_ID)
    assert spec.entry_point == AMR4WD_ENV_ENTRY_POINT
    assert spec.kwargs == {
        "env_cfg_entry_point": AMR4WD_ENV_CFG_ENTRY_POINT,
        "rsl_rl_cfg_entry_point": AMR4WD_RSL_RL_CFG_ENTRY_POINT,
    }
    assert spec.disable_env_checker is True


def test_registration_is_idempotent_and_static_gate_passes():
    """Repeated imports cannot replace task, and source-declaration checks pass."""

    original_spec = gym.spec(AMR4WD_TASK_ID)
    register_amr4wd_task()
    assert gym.spec(AMR4WD_TASK_ID) is original_spec
    report = build_report()
    assert report["static_registration_ready"] is True
    assert report["gym_make_runtime_executed"] is False
    assert all(report["checks"].values())
