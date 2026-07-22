"""Small deterministic A* planner used only as evaluation reference."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence


GridCell = tuple[int, int]
Point = tuple[float, float]


def _blocked(
    point: Point,
    obstacle_centers: Sequence[Sequence[float]],
    obstacle_sizes: Sequence[Sequence[float]],
    obstacle_active: Sequence[bool],
    inflation_m: float,
) -> bool:
    for center, size, active in zip(
        obstacle_centers, obstacle_sizes, obstacle_active, strict=True
    ):
        if not active:
            continue
        if (
            abs(point[0] - float(center[0])) <= float(size[0]) / 2.0 + inflation_m
            and abs(point[1] - float(center[1])) <= float(size[1]) / 2.0 + inflation_m
        ):
            return True
    return False


def plan_reference_path(
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    obstacle_centers: Sequence[Sequence[float]],
    obstacle_sizes: Sequence[Sequence[float]],
    obstacle_active: Sequence[bool],
    *,
    arena_half_extent_m: float = 4.0,
    robot_radius_m: float = 0.34,
    resolution_m: float = 0.20,
) -> list[list[float]]:
    """Return collision-inflated 8-connected A* path, or empty list if impossible."""
    if arena_half_extent_m <= 0.0 or robot_radius_m < 0.0 or resolution_m <= 0.0:
        raise ValueError("arena, radius, and resolution must be valid positive values")
    if not (
        len(obstacle_centers) == len(obstacle_sizes) == len(obstacle_active)
    ):
        raise ValueError("obstacle centers, sizes, and active flags must have equal length")
    start = (float(start_xy[0]), float(start_xy[1]))
    goal = (float(goal_xy[0]), float(goal_xy[1]))
    limit = arena_half_extent_m - robot_radius_m
    if any(abs(value) > limit for value in (*start, *goal)):
        return []
    if _blocked(start, obstacle_centers, obstacle_sizes, obstacle_active, robot_radius_m):
        return []
    if _blocked(goal, obstacle_centers, obstacle_sizes, obstacle_active, robot_radius_m):
        return []

    count = int(math.floor((2.0 * limit) / resolution_m)) + 1

    def to_cell(point: Point) -> GridCell:
        return (
            int(round((point[0] + limit) / resolution_m)),
            int(round((point[1] + limit) / resolution_m)),
        )

    def to_point(cell: GridCell) -> Point:
        return (-limit + cell[0] * resolution_m, -limit + cell[1] * resolution_m)

    start_cell, goal_cell = to_cell(start), to_cell(goal)
    moves = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )
    queue: list[tuple[float, float, GridCell]] = [(0.0, 0.0, start_cell)]
    cost = {start_cell: 0.0}
    parent: dict[GridCell, GridCell] = {}
    visited: set[GridCell] = set()

    while queue:
        _, current_cost, current = heapq.heappop(queue)
        if current in visited:
            continue
        visited.add(current)
        if current == goal_cell:
            break
        for dx, dy, step_cost in moves:
            neighbor = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbor[0] < count and 0 <= neighbor[1] < count):
                continue
            point = to_point(neighbor)
            if _blocked(
                point,
                obstacle_centers,
                obstacle_sizes,
                obstacle_active,
                robot_radius_m,
            ):
                continue
            candidate = current_cost + step_cost * resolution_m
            if candidate >= cost.get(neighbor, float("inf")):
                continue
            cost[neighbor] = candidate
            parent[neighbor] = current
            heuristic = math.dist(point, goal)
            heapq.heappush(queue, (candidate + heuristic, candidate, neighbor))

    if goal_cell not in visited:
        return []
    cells = [goal_cell]
    while cells[-1] != start_cell:
        cells.append(parent[cells[-1]])
    cells.reverse()
    path = [[start[0], start[1]]]
    path.extend([[*to_point(cell)] for cell in cells[1:-1]])
    path.append([goal[0], goal[1]])
    return path
