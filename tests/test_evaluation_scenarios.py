"""Pure-Python tests for deterministic Isaac acceptance scenario contracts."""

from __future__ import annotations

import random

import pytest

from src.isaac_lab.evaluation_scenarios import (
    MAX_OBSTACLES,
    OBSERVATION_DIM,
    EvaluationScenario,
    random_unseen_scenario,
    required_acceptance_scenarios,
)


def test_required_acceptance_scenarios_cover_named_cases() -> None:
    scenarios = required_acceptance_scenarios(1000)
    assert [scenario.name for scenario in scenarios] == [
        "easy_nearby_goal",
        "goal_behind_robot",
        "long_distance_goal",
        "start_near_boundary",
        "random_start_heading_target",
        "mild_dynamics_variation",
        "mild_observation_noise",
        "obstacle_blocking_direct_path",
    ]
    assert [scenario.seed for scenario in scenarios] == list(range(1000, 1008))
    assert all(len(scenario.obstacle_active) == MAX_OBSTACLES for scenario in scenarios)
    assert any(any(scenario.obstacle_active) for scenario in scenarios)
    assert {scenario.category for scenario in scenarios} == {
        "stress",
        "robustness",
        "obstacle",
    }


def test_random_unseen_scenario_reproducible_and_does_not_touch_global_rng() -> None:
    random.seed(73)
    state_before = random.getstate()
    first = random_unseen_scenario(91234)
    state_after = random.getstate()
    second = random_unseen_scenario(91234)
    different = random_unseen_scenario(91235)

    assert first == second
    assert first != different
    assert state_before == state_after
    assert len(first.observation_bias) == OBSERVATION_DIM
    assert 1 <= sum(first.obstacle_active) <= MAX_OBSTACLES


def test_scenario_validation_rejects_bad_dimensions_and_unsafe_values() -> None:
    valid = random_unseen_scenario(7)
    EvaluationScenario(**{**valid.__dict__, "friction": 0.0})
    with pytest.raises(ValueError, match="friction"):
        EvaluationScenario(**{**valid.__dict__, "friction": 0.0}).validate()
    with pytest.raises(ValueError, match="four motor"):
        EvaluationScenario(**{**valid.__dict__, "motor_strength": (1.0,)}).validate()
    with pytest.raises(ValueError, match="observation-bias"):
        EvaluationScenario(**{**valid.__dict__, "observation_bias": (0.0,)}).validate()


def test_random_scenario_has_safe_start_goal_separation() -> None:
    for seed in range(50):
        scenario = random_unseen_scenario(seed)
        scenario.validate()
        dx = scenario.goal_xy[0] - scenario.start_xy[0]
        dy = scenario.goal_xy[1] - scenario.start_xy[1]
        assert dx * dx + dy * dy >= 4.0


def test_nominal_random_scenario_has_no_obstacles() -> None:
    scenario = random_unseen_scenario(1234, include_obstacles=False, category="nominal")
    assert not any(scenario.obstacle_active)
    assert scenario.category == "nominal"
