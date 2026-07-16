"""Unit tests for src.kinematics. Run: pytest tests/test_kinematics.py -v"""
import numpy as np
import pytest

from src.kinematics import (
    RobotParams,
    body_to_wheel,
    clip_action,
    normalize_angle,
    step_pose,
    wheel_to_body,
)

PARAMS = RobotParams()
TOL = 1e-9


def test_equal_wheels_straight_line():
    """Equal wheel speeds -> omega == 0, pure straight motion."""
    v, omega = wheel_to_body(4.0, 4.0, PARAMS.r, PARAMS.L)
    assert np.isclose(v, PARAMS.r * 4.0)
    assert np.isclose(omega, 0.0, atol=TOL)


def test_opposite_wheels_pure_rotation():
    """w_left == -w_right -> v == 0, rotation in place."""
    v, omega = wheel_to_body(-6.0, 6.0, PARAMS.r, PARAMS.L)
    assert np.isclose(v, 0.0, atol=TOL)
    assert np.isclose(omega, PARAMS.r * 12.0 / PARAMS.L)


def test_asymmetric_wheels_arc():
    """Asymmetric wheels -> arc; v and omega match formula."""
    v, omega = wheel_to_body(4.0, 6.0, PARAMS.r, PARAMS.L)
    assert np.isclose(v, PARAMS.r * 10.0 / 2.0)
    assert np.isclose(omega, PARAMS.r * 2.0 / PARAMS.L)


def test_inverse_kinematics_roundtrip():
    """body_to_wheel inverts wheel_to_body."""
    w_left, w_right = 4.0, 6.0
    v, omega = wheel_to_body(w_left, w_right, PARAMS.r, PARAMS.L)
    wl_back, wr_back = body_to_wheel(v, omega, PARAMS.r, PARAMS.L)
    assert np.isclose(wl_back, w_left, atol=TOL)
    assert np.isclose(wr_back, w_right, atol=TOL)


def test_normalize_angle_positive_wrap():
    """3*pi wraps to +pi."""
    assert np.isclose(normalize_angle(3 * np.pi), np.pi, atol=1e-12)


def test_normalize_angle_negative_wrap():
    """-3*pi wraps to -pi."""
    assert np.isclose(normalize_angle(-3 * np.pi), -np.pi, atol=1e-12)


def test_normalize_angle_zero_unchanged():
    assert np.isclose(normalize_angle(0.0), 0.0, atol=TOL)


def test_step_pose_rotation_in_place():
    """v=0, omega>0 -> x,y unchanged, theta += dt*omega."""
    state = np.array([1.0, 2.0, 0.0])
    new = step_pose(state, v=0.0, omega=1.0, dt=PARAMS.dt)
    assert np.isclose(new[0], 1.0, atol=TOL)
    assert np.isclose(new[1], 2.0, atol=TOL)
    assert np.isclose(new[2], PARAMS.dt * 1.0)


def test_step_pose_straight_line():
    """omega=0, heading 0 -> x advances by dt*v, y unchanged."""
    state = np.array([0.0, 0.0, 0.0])
    new = step_pose(state, v=0.5, omega=0.0, dt=PARAMS.dt)
    assert np.isclose(new[0], PARAMS.dt * 0.5)
    assert np.isclose(new[1], 0.0, atol=TOL)


def test_clip_action_saturates():
    """Out-of-range action clipped to limits."""
    action = np.array([2.0, -5.0])
    clipped = clip_action(action, PARAMS.v_max, PARAMS.omega_max)
    assert np.isclose(clipped[0], PARAMS.v_max)
    assert np.isclose(clipped[1], -PARAMS.omega_max)


def test_clip_action_in_range_unchanged():
    action = np.array([0.3, 0.7])
    clipped = clip_action(action, PARAMS.v_max, PARAMS.omega_max)
    assert np.allclose(clipped, action)


def test_invalid_radius_raises():
    with pytest.raises(ValueError):
        wheel_to_body(1.0, 1.0, r=0.0, L=0.3)


def test_invalid_state_shape_raises():
    with pytest.raises(ValueError):
        step_pose(np.array([0.0, 0.0]), v=0.1, omega=0.0, dt=0.05)