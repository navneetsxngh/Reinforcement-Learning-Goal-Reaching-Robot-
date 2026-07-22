"""Equivalent left/right skid-steer kinematics for the four-wheel AMR.

Chapter 4 (forward/inverse kinematics) and Chapter 5 (pose integration)
turned into reusable, tested functions. No RL dependency here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotParams:
    """Physical + control limits for the canonical AMR4WD robot.

    Attributes:
        r: wheel radius in meters.
        L: wheel separation in meters.
        dt: simulation step in seconds.
        v_max: max linear velocity in m/s (action limit).
        omega_max: max angular velocity in rad/s (action limit).
    """

    r: float = 0.13
    L: float = 0.47
    dt: float = 0.05
    v_max: float = 1.2
    omega_max: float = 2.5


def normalize_angle(theta: float) -> float:
    """Wrap angle to (-pi, pi] using sin/cos sign (atan2).

    Input: theta in radians (any magnitude).
    Output: equivalent angle in (-pi, pi].
    Prevents heading drift across long episodes.
    """
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


def wheel_to_body(
    w_left: float, w_right: float, r: float, L: float
) -> tuple[float, float]:
    """Forward kinematics: wheel angular speeds -> body velocity.

    Inputs:
        w_left, w_right: wheel angular speeds in rad/s.
        r: wheel radius in meters.
        L: wheel separation in meters.
    Output: (v, omega) where v in m/s, omega in rad/s.
    Formula: v = r*(w_right + w_left)/2, omega = r*(w_right - w_left)/L.
    """
    if r <= 0:
        raise ValueError(f"wheel radius r must be positive, got {r}")
    if L <= 0:
        raise ValueError(f"wheel separation L must be positive, got {L}")
    v = r * (w_right + w_left) / 2.0
    omega = r * (w_right - w_left) / L
    return float(v), float(omega)


def body_to_wheel(
    v: float, omega: float, r: float, L: float
) -> tuple[float, float]:
    """Inverse kinematics: body velocity -> wheel angular speeds.

    Inputs:
        v: linear velocity in m/s.
        omega: angular velocity in rad/s.
        r: wheel radius in meters.
        L: wheel separation in meters.
    Output: (w_left, w_right) in rad/s.
    Formula: w_right = v/r + omega*L/(2r), w_left = v/r - omega*L/(2r).
    """
    if r <= 0:
        raise ValueError(f"wheel radius r must be positive, got {r}")
    if L <= 0:
        raise ValueError(f"wheel separation L must be positive, got {L}")
    w_right = v / r + omega * L / (2.0 * r)
    w_left = v / r - omega * L / (2.0 * r)
    return float(w_left), float(w_right)


def step_pose(
    state: np.ndarray, v: float, omega: float, dt: float
) -> np.ndarray:
    """Integrate one planar time step of the AMR skid-steer approximation.

    Inputs:
        state: np.ndarray shape (3,) = [x, y, theta] (meters, radians).
        v: linear velocity in m/s.
        omega: angular velocity in rad/s.
        dt: time step in seconds.
    Output: new np.ndarray shape (3,) = [x_next, y_next, theta_next].
    Formula (Chapter 5):
        x_next = x + dt*v*cos(theta)
        y_next = y + dt*v*sin(theta)
        theta_next = theta + dt*omega
    """
    state = np.asarray(state, dtype=float)
    if state.shape != (3,):
        raise ValueError(f"state must have shape (3,), got {state.shape}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    x, y, theta = state
    x_next = x + dt * v * np.cos(theta)
    y_next = y + dt * v * np.sin(theta)
    theta_next = theta + dt * omega
    return np.array([x_next, y_next, theta_next], dtype=float)


def clip_action(
    action: np.ndarray, v_max: float, omega_max: float
) -> np.ndarray:
    """Safety clip: saturate action to velocity limits OUTSIDE the policy.

    Inputs:
        action: np.ndarray shape (2,) = [linear_velocity, angular_velocity].
        v_max: max absolute linear velocity in m/s.
        omega_max: max absolute angular velocity in rad/s.
    Output: clipped np.ndarray shape (2,).
    Safety rule: clipping stays outside learned policy.
    """
    action = np.asarray(action, dtype=float)
    if action.shape != (2,):
        raise ValueError(f"action must have shape (2,), got {action.shape}")
    if v_max <= 0 or omega_max <= 0:
        raise ValueError("v_max and omega_max must be positive")
    clipped = np.array(
        [
            np.clip(action[0], -v_max, v_max),
            np.clip(action[1], -omega_max, omega_max),
        ],
        dtype=float,
    )
    return clipped
