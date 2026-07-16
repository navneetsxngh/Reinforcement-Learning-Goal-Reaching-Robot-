"""Geometry helpers for goal-reaching: distance, bearing, heading error.

Pure functions, no RL dependency. normalize_angle is reused from kinematics so
angle wrapping has one implementation across the project.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .kinematics import normalize_angle


def _as_xy(point: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Convert a 2-element sequence to (x, y) floats with validation."""
    arr = np.asarray(point, dtype=float).ravel()
    if arr.size != 2:
        raise ValueError(f"point must have 2 elements, got {arr.size}")
    return float(arr[0]), float(arr[1])


def distance(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Euclidean distance between two 2D points.

    Inputs: a, b are (x, y) sequences.
    Output: distance in the same units as the inputs (meters in this project).
    Formula: sqrt((bx-ax)^2 + (by-ay)^2).
    """
    ax, ay = _as_xy(a)
    bx, by = _as_xy(b)
    return float(np.hypot(bx - ax, by - ay))


def goal_bearing(
    position: Sequence[float] | np.ndarray, goal: Sequence[float] | np.ndarray
) -> float:
    """Angle from robot position to goal, in world frame radians.

    Inputs: position, goal are (x, y).
    Output: angle in radians in (-pi, pi]; 0 = +x axis, pi/2 = +y axis.
    Formula: atan2(goal_y - pos_y, goal_x - pos_x).
    """
    px, py = _as_xy(position)
    gx, gy = _as_xy(goal)
    return float(np.arctan2(gy - py, gx - px))


def heading_error(theta: float, target_angle: float) -> float:
    """Shortest signed angle from heading theta to target_angle.

    Inputs: theta, target_angle in radians.
    Output: signed error in (-pi, pi]; positive = turn left (CCW), negative = turn right.
    Formula: normalize_angle(target_angle - theta).
    """
    return normalize_angle(target_angle - theta)


def relative_goal_bearing(
    theta: float,
    position: Sequence[float] | np.ndarray,
    goal: Sequence[float] | np.ndarray,
) -> float:
    """Bearing to the goal in the robot's own frame (0 = straight ahead).

    Inputs:
        theta: robot heading in radians (world frame).
        position: robot (x, y).
        goal: goal (x, y).
    Output: signed bearing in (-pi, pi]; 0 = goal dead ahead, positive = goal to the left.
    Formula: normalize_angle(goal_bearing(position, goal) - theta).
    """
    return normalize_angle(goal_bearing(position, goal) - theta)