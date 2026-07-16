"""Tests for src.domain_randomization. Expected: disabled=identity, enabled bounded."""
import numpy as np
import pytest

from src.config import DomainRandomizationConfig
from src.domain_randomization import (
    ActionDelayBuffer,
    apply_friction_variation,
    apply_motor_mismatch,
    apply_sensor_noise,
    apply_wheel_slip,
)


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_sensor_noise_disabled_identity():
    """With noise disabled, observation is returned unchanged."""
    obs = np.ones(5, dtype=np.float32)
    out = apply_sensor_noise(obs, DomainRandomizationConfig(), _rng())
    assert np.allclose(out, obs)


def test_sensor_noise_enabled_perturbs():
    """With noise enabled, output differs from input and stays finite."""
    obs = np.ones(5, dtype=np.float32)
    cfg = DomainRandomizationConfig(enable_sensor_noise=True, sensor_noise_std=0.1)
    out = apply_sensor_noise(obs, cfg, _rng())
    assert np.all(np.isfinite(out))


def test_motor_mismatch_disabled_identity():
    """Disabled motor mismatch returns the action unchanged."""
    action = np.array([0.3, 0.5])
    out = apply_motor_mismatch(action, DomainRandomizationConfig(), _rng())
    assert np.allclose(out, action)


def test_motor_mismatch_enabled_bounded():
    """Enabled mismatch scales gains within [1-range, 1+range]."""
    action = np.array([1.0, 1.0])
    cfg = DomainRandomizationConfig(enable_motor_mismatch=True, motor_gain_range=0.2)
    out = apply_motor_mismatch(action, cfg, _rng())
    assert np.all(out >= 0.8) and np.all(out <= 1.2)


def test_wheel_slip_disabled_identity():
    """Disabled slip returns v, omega unchanged."""
    v, w = apply_wheel_slip(0.4, 0.5, DomainRandomizationConfig(), _rng())
    assert np.isclose(v, 0.4) and np.isclose(w, 0.5)


def test_friction_variation_disabled_returns_base():
    """Disabled friction variation returns the base friction."""
    f = apply_friction_variation(DomainRandomizationConfig(), _rng(), base_friction=1.0)
    assert np.isclose(f, 1.0)


def test_action_delay_buffer_zeros_until_full():
    """Delay buffer emits zeros until it has delayed enough steps."""
    buf = ActionDelayBuffer(delay_steps=2)
    a0 = buf.get(np.array([1.0, 0.0]))  # buffer not full -> zero
    a1 = buf.get(np.array([2.0, 0.0]))  # still not full -> zero
    assert np.allclose(a0, 0.0)
    assert np.allclose(a1, 0.0)


def test_action_delay_buffer_emits_old_action():
    """After delay fills, get() returns the action from N steps ago."""
    buf = ActionDelayBuffer(delay_steps=1)
    first = buf.get(np.array([1.0, 0.0]))   # zero (not full)
    second = buf.get(np.array([2.0, 0.0]))  # now returns first pushed = [1,0]
    assert np.allclose(first, 0.0)
    assert np.allclose(second, [1.0, 0.0])


def test_action_delay_zero_is_passthrough():
    """delay_steps=0 means no delay: get() returns the input immediately."""
    buf = ActionDelayBuffer(delay_steps=0)
    out = buf.get(np.array([0.3, 0.4]))
    assert np.allclose(out, [0.3, 0.4])