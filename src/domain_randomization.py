"""Domain randomization for sim-to-real transfer.

Every perturbation is disabled by default (flags in DomainRandomizationConfig).
The environment calls these functions only when the corresponding flag is True,
so default training is clean and deterministic.

Perturbations:
- sensor noise:        Gaussian noise added to the observation vector.
- action delay:        commands lag by N steps (robot executes stale commands).
- motor gain mismatch: per-side gain differs from nominal (asymmetric wheels).
- wheel slip:          effective velocity reduced by a random slip factor.
- friction variation:  ground friction varies (used by PyBullet later).
"""
from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

from .config import DomainRandomizationConfig


def apply_sensor_noise(
    obs: Sequence[float] | np.ndarray,
    config: DomainRandomizationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Gaussian noise to an observation vector.

    Inputs:
        obs: observation array (any length).
        config: provides sensor_noise_std (0 = no noise).
        rng: numpy Generator for reproducible noise.
    Output: noisy observation as np.ndarray.
    """
    if not config.enable_sensor_noise or config.sensor_noise_std == 0:
        return np.asarray(obs, dtype=np.float32).copy()
    arr = np.asarray(obs, dtype=np.float32)
    noise = rng.normal(0.0, config.sensor_noise_std, size=arr.shape).astype(np.float32)
    return arr + noise


def apply_motor_mismatch(
    action: Sequence[float] | np.ndarray,
    config: DomainRandomizationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a per-channel multiplicative gain mismatch to [v, omega].

    Each channel scaled by a gain in [1 - range, 1 + range], sampled once per call.
    Models left/right motor asymmetry that drifts the robot off a straight line.
    """
    if not config.enable_motor_mismatch:
        return np.asarray(action, dtype=np.float64).copy()
    arr = np.asarray(action, dtype=np.float64)
    gains = rng.uniform(1.0 - config.motor_gain_range, 1.0 + config.motor_gain_range, size=2)
    return arr * gains


def apply_wheel_slip(
    v: float,
    omega: float,
    config: DomainRandomizationConfig,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Reduce effective linear and angular velocity by a random slip factor.

    Inputs: v (m/s), omega (rad/s), config with wheel_slip_range, rng.
    Output: (v_slip, omega_slip) with slip in [1 - range, 1 + range].
    Slip > 1 would over-speed, so we clamp the lower bound at 0 to avoid reversal.
    """
    if not config.enable_wheel_slip:
        return float(v), float(omega)
    slip = rng.uniform(max(0.0, 1.0 - config.wheel_slip_range), 1.0 + config.wheel_slip_range)
    return float(v * slip), float(omega * slip)


def apply_friction_variation(
    config: DomainRandomizationConfig,
    rng: np.random.Generator,
    base_friction: float = 1.0,
) -> float:
    """Sample a friction coefficient varied around base_friction.

    Used later by the PyBullet environment to randomize ground friction.
    Output: friction in [base*(1-range), base*(1+range)].
    """
    if not config.enable_friction_variation:
        return float(base_friction)
    factor = rng.uniform(1.0 - config.friction_range, 1.0 + config.friction_range)
    return float(base_friction * factor)


class ActionDelayBuffer:
    """FIFO buffer that delays commanded actions by N steps.

    Until the buffer fills, it emits zero action (robot stands still), then
    begins emitting the delayed command stream. Call get(action) each step.
    """

    def __init__(self, delay_steps: int) -> None:
        if delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        self._delay = delay_steps
        self._buffer: deque = deque(maxlen=delay_steps + 1) if delay_steps > 0 else None

    def get(self, action: Sequence[float] | np.ndarray) -> np.ndarray:
        """Push the latest action and return the action delayed by N steps.

        Input: current commanded action.
        Output: action from N steps ago, or zeros if the buffer is not full yet.
        """
        arr = np.asarray(action, dtype=np.float64).ravel()
        if self._buffer is None or self._delay == 0:
            return arr.copy()
        self._buffer.append(arr.copy())
        if len(self._buffer) <= self._delay:
            return np.zeros_like(arr)
        return self._buffer[0].copy()

    def reset(self) -> None:
        """Clear the buffer (call on episode reset)."""
        if self._buffer is not None:
            self._buffer.clear()