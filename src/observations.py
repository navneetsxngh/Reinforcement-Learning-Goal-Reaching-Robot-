"""Shared observation builder for the goal-reaching robot.

Single source of truth so the Gymnasium environment, the PyBullet environment,
and the ROS 2 policy node produce an IDENTICAL five-element observation. This
avoids copy-paste drift: if the observation ever changes, it changes here only.

Observation vector (shape (5,), float32):
    index 0: relative_goal_distance  - distance to goal / arena diagonal
    index 1: relative_goal_bearing   - (goal bearing - heading) / pi
    index 2: heading_error           - signed heading error / pi
    index 3: linear_velocity         - v / v_max
    index 4: angular_velocity        - omega / omega_max

Each element is dimensionless and roughly in [-1, 1] (distance in [0, ~1]).
Normalization keeps neural-network inputs on a similar scale so training is stable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .geometry import distance, goal_bearing, heading_error, relative_goal_bearing


@dataclass(frozen=True)
class ObservationContext:
    """Scale constants needed to normalize the observation.

    Attributes:
        arena_width: arena width in meters (distance normalization denominator).
        arena_height: arena height in meters.
        v_max: max linear velocity in m/s (velocity normalization denominator).
        omega_max: max angular velocity in rad/s.
    """

    arena_width: float
    arena_height: float
    v_max: float
    omega_max: float

    def __post_init__(self) -> None:
        if self.arena_width <= 0 or self.arena_height <= 0:
            raise ValueError("arena dimensions must be positive")
        if self.v_max <= 0 or self.omega_max <= 0:
            raise ValueError("v_max and omega_max must be positive")

    @property
    def diagonal(self) -> float:
        """Arena diagonal in meters; used to normalize goal distance into [0, ~1]."""
        return float(np.hypot(self.arena_width, self.arena_height))


def build_observation(
    state: Sequence[float] | np.ndarray,
    goal: Sequence[float] | np.ndarray,
    linear_velocity: float,
    angular_velocity: float,
    context: ObservationContext,
) -> np.ndarray:
    """Build the normalized five-element observation vector.

    Inputs:
        state: robot pose [x, y, theta] (meters, radians). theta is world-frame heading.
        goal: goal position [x, y] in meters.
        linear_velocity: robot forward linear velocity in m/s.
        angular_velocity: robot angular velocity in rad/s.
        context: ObservationContext with arena size and velocity limits.

    Output: np.ndarray shape (5,), dtype float32, normalized as described in the
    module docstring.

    Why each element:
        - relative_goal_distance: tells the policy how far the goal is.
        - relative_goal_bearing: tells the policy which way to turn (robot frame).
        - heading_error: redundant with bearing for some controllers, but useful as
          a clean signed error signal; kept for parity across environments.
        - linear_velocity, angular_velocity: current motion so the policy can shape
          smooth, jerk-free commands.
    """
    state_arr = np.asarray(state, dtype=float).ravel()
    goal_arr = np.asarray(goal, dtype=float).ravel()
    if state_arr.size < 3:
        raise ValueError(f"state must have at least [x, y, theta], got {state_arr.size}")
    if goal_arr.size < 2:
        raise ValueError(f"goal must have at least [x, y], got {goal_arr.size}")

    pos = state_arr[:2]
    theta = float(state_arr[2])
    dist = distance(pos, goal_arr[:2])
    rel_bearing = relative_goal_bearing(theta, pos, goal_arr[:2])
    head_err = heading_error(theta, goal_bearing(pos, goal_arr[:2]))

    obs = np.array(
        [
            dist / context.diagonal,
            rel_bearing / np.pi,
            head_err / np.pi,
            linear_velocity / context.v_max,
            angular_velocity / context.omega_max,
        ],
        dtype=np.float32,
    )
    return obs


def observation_description() -> list[str]:
    """Return a beginner-friendly description of each observation element."""
    return [
        "0: relative_goal_distance = distance to goal / arena diagonal (in [0, ~1])",
        "1: relative_goal_bearing  = (goal bearing - heading) / pi (in [-1, 1])",
        "2: heading_error          = signed heading error / pi (in [-1, 1])",
        "3: linear_velocity        = v / v_max (in [-1, 1])",
        "4: angular_velocity       = omega / omega_max (in [-1, 1])",
    ]