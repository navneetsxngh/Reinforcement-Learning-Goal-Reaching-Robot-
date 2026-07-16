"""Safety layer that stays OUTSIDE the learned policy.

Project rule: clipping, emergency stop, watchdogs, and speed limits must remain
outside the policy. The policy outputs a raw action; this module makes it safe
before it reaches the robot or simulator.

clip_action is re-imported from kinematics (single implementation).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .kinematics import clip_action


class EmergencyStop:
    """Latching emergency stop. When active, all commands become zero velocity.

    The policy never sees this flag; it is enforced here and in the safety node.
    Once triggered it stays active until explicitly reset.
    """

    def __init__(self) -> None:
        self._active: bool = False

    def trigger(self) -> None:
        """Activate the emergency stop. Subsequent commands become zero."""
        self._active = True

    def reset(self) -> None:
        """Clear the emergency stop so commands flow normally again."""
        self._active = False

    @property
    def is_active(self) -> bool:
        """True if the emergency stop is currently latched on."""
        return self._active

    def apply(self, action: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return zero action if active, otherwise the action unchanged.

        Input: action = [linear_velocity, angular_velocity].
        Output: zero vector if active, else the input as a float array.
        """
        arr = np.asarray(action, dtype=float).ravel()
        if arr.size != 2:
            raise ValueError(f"action must have 2 elements, got {arr.size}")
        if self._active:
            return np.zeros(2, dtype=float)
        return arr.copy()


class Watchdog:
    """Timeout watchdog for real-robot / ROS 2 deployment.

    If no command is received within `timeout_steps` ticks, the watchdog trips
    and the system should issue a safe stop. This is a placeholder; the ROS 2
    safety node wires it to command arrivals.
    """

    def __init__(self, timeout_steps: int = 10) -> None:
        if timeout_steps <= 0:
            raise ValueError("timeout_steps must be positive")
        self._timeout = timeout_steps
        self._since_last: int = 0

    def tick(self) -> None:
        """Advance one step without a command. Increments the idle counter."""
        self._since_last += 1

    def feed(self) -> None:
        """Report a command arrived; resets the idle counter."""
        self._since_last = 0

    def check_timeout(self) -> bool:
        """True if too many steps passed without a command (safe stop needed)."""
        return self._since_last >= self._timeout


def safe_command(
    action: Sequence[float] | np.ndarray,
    v_max: float,
    omega_max: float,
    estop: EmergencyStop | None = None,
) -> np.ndarray:
    """Make a policy command safe: emergency-stop override then velocity clipping.

    Inputs:
        action: raw policy output [linear_velocity, angular_velocity].
        v_max: max absolute linear velocity in m/s.
        omega_max: max absolute angular velocity in rad/s.
        estop: optional EmergencyStop; if active, returns zero regardless of action.

    Output: safe command as np.ndarray shape (2,).

    Order matters: e-stop first (hard zero), then clip (enforce speed limits).
    The policy never bypasses either layer.
    """
    if estop is not None and estop.is_active:
        return np.zeros(2, dtype=float)
    return clip_action(action, v_max, omega_max)