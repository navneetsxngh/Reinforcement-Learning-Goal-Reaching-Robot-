"""Static contract tests for remote-only Isaac evaluator."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_isaac_lab_goal.py"


def test_evaluator_parseable_without_local_isaac_installation() -> None:
    ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_evaluator_enforces_same_scenario_bounded_retry_contract() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'parser.add_argument("--max_retries_per_test", type=int, default=3)' in source
    assert "base_env.set_next_reset_scenario(0, scenario_dict)" in source
    assert "should_retry(scenario_records, args.max_retries_per_test)" in source
    assert "torch.manual_seed(scenario.seed)" in source
    assert 'parser.add_argument(\n    "--nominal_episodes"' in source
    assert '"--min_nominal_success_rate"' in source
    assert "default=0.90" in source
    assert '"nominal_empty_world_' in source
    assert 'summary["nominal_first_attempt_success_rate"]' in source
    assert "Checkpoint rejected: nominal empty-world first-attempt success" in source
    assert "runner.get_inference_policy" in source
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


def test_evaluator_writes_required_artifacts_and_detailed_trajectories() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for required in (
        'default="artifacts/evaluation"',
        "write_evaluation_artifacts(",
        '"executed_trajectory_m"',
        '"planned_trajectory_m"',
        "plan_reference_path(",
        '"scenario_definition"',
        '"collision_point_m"',
        "_failure_reason(",
    ):
        assert required in source


def test_final_table_columns_are_exact_and_ordered() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    assignment = next(
        node for node in tree.body if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FINAL_COLUMNS" for target in node.targets
        )
    )
    assert ast.literal_eval(assignment.value) == (
        "Scenario",
        "Seed",
        "Attempts",
        "Retries",
        "Result",
        "Failure Reason",
        "Time to Goal",
        "Final Distance",
    )
