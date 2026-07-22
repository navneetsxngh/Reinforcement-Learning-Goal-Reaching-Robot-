"""Offline contract checks for Isaac-only scenario retry environment."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / "src" / "isaac_lab" / "direct_goal_env.py"


def _environment_class() -> ast.ClassDef:
    tree = ast.parse(ENVIRONMENT.read_text(encoding="utf-8"))
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AMR4WDNavigationEnv"
    )


def test_retry_api_and_complete_scenario_contract_exist() -> None:
    environment = _environment_class()
    methods = {
        node.name for node in environment.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"capture_scenario", "set_next_reset_scenario", "reset", "_restore_scenario"} <= methods

    source = ENVIRONMENT.read_text(encoding="utf-8")
    for key in (
        '"start_xy"',
        '"start_yaw"',
        '"goal_xy"',
        '"obstacle_centers"',
        '"obstacle_active"',
        '"obstacle_sizes"',
        '"motor_strength"',
        '"action_lag_alpha"',
        '"observation_bias"',
        '"friction"',
    ):
        assert key in source
    assert "sorted(self._pending_reset_scenarios)" in source
    assert "super().reset(seed=seed, options=options)" in source


def test_invalid_state_and_separate_reward_logging_contract_exist() -> None:
    source = ENVIRONMENT.read_text(encoding="utf-8")
    assert "completed_invalid_state" in source
    assert "completed_failure_reason" in source
    assert 'FAILURE_INVALID_STATE = 5' in source
    assert 'f"Episode_Reward/{name}"' in source
    assert 'f"Episode_Termination/{name}"' in source
    assert "torch.nan_to_num" in source

