"""Tests for src.safety. Expected: clip saturation, e-stop zeroes, watchdog, override."""
import numpy as np
import pytest

from src.safety import EmergencyStop, Watchdog, safe_command


def test_estop_zeros_command_when_active():
    """Active e-stop returns zero velocity regardless of input action."""
    estop = EmergencyStop()
    estop.trigger()
    out = estop.apply(np.array([0.4, 0.8]))
    assert np.allclose(out, np.zeros(2))
    assert estop.is_active


def test_estop_passthrough_when_inactive():
    """Inactive e-stop passes the action through unchanged."""
    estop = EmergencyStop()
    out = estop.apply(np.array([0.4, 0.8]))
    assert np.allclose(out, [0.4, 0.8])


def test_estop_latches_until_reset():
    """E-stop stays active after trigger until reset() is called."""
    estop = EmergencyStop()
    estop.trigger()
    assert estop.is_active
    estop.reset()
    assert not estop.is_active


def test_safe_command_estop_overrides_clip():
    """E-stop wins over clipping: active e-stop returns zero even for valid action."""
    estop = EmergencyStop()
    estop.trigger()
    out = safe_command(np.array([0.3, 0.7]), v_max=0.5, omega_max=1.0, estop=estop)
    assert np.allclose(out, np.zeros(2))


def test_safe_command_clips_without_estop():
    """Without e-stop, safe_command clips out-of-range actions to limits."""
    out = safe_command(np.array([2.0, -5.0]), v_max=0.5, omega_max=1.0)
    assert np.isclose(out[0], 0.5)
    assert np.isclose(out[1], -1.0)


def test_watchdog_timeout_after_ticks():
    """Watchdog trips after timeout_steps ticks without a feed()."""
    wd = Watchdog(timeout_steps=3)
    assert not wd.check_timeout()
    wd.tick()
    wd.tick()
    assert not wd.check_timeout()
    wd.tick()
    assert wd.check_timeout()


def test_watchdog_feed_resets():
    """feed() resets the idle counter so no timeout."""
    wd = Watchdog(timeout_steps=3)
    wd.tick()
    wd.feed()
    assert not wd.check_timeout()


def test_watchdog_rejects_nonpositive_timeout():
    """Non-positive timeout must raise ValueError."""
    with pytest.raises(ValueError):
        Watchdog(timeout_steps=0)
