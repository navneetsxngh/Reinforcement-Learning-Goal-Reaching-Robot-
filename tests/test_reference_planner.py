"""Tests for obstacle-aware A* evaluation reference."""

from __future__ import annotations

from src.isaac_lab.reference_planner import plan_reference_path


def test_open_world_plan_connects_start_and_goal() -> None:
    path = plan_reference_path((-2.0, 0.0), (2.0, 0.0), [], [], [])
    assert path[0] == [-2.0, 0.0]
    assert path[-1] == [2.0, 0.0]


def test_blocking_obstacle_creates_detour() -> None:
    path = plan_reference_path(
        (-2.0, 0.0),
        (2.0, 0.0),
        [(0.0, 0.0)],
        [(0.8, 1.0)],
        [True],
        resolution_m=0.1,
    )
    assert path
    assert any(abs(point[1]) > 0.84 for point in path)
    for x, y in path[1:-1]:
        assert not (abs(x) <= 0.4 + 0.34 and abs(y) <= 0.5 + 0.34)


def test_planner_is_deterministic() -> None:
    args = ((-2.0, -1.0), (2.0, 1.0), [(0.0, 0.0)], [(0.5, 0.8)], [True])
    assert plan_reference_path(*args) == plan_reference_path(*args)


def test_planner_rejects_goal_outside_safe_arena() -> None:
    assert plan_reference_path((0.0, 0.0), (3.9, 0.0), [], [], []) == []
