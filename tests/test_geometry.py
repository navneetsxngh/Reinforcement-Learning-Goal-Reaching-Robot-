"""Tests for src.geometry. Expected: distance, bearing, heading error, wrap."""
import numpy as np
import pytest

from src.geometry import (
    distance,
    goal_bearing,
    heading_error,
    relative_goal_bearing,
)


def test_distance_basic():
    """distance between (0,0) and (3,4) is 5 (3-4-5 triangle)."""
    assert np.isclose(distance((0, 0), (3, 4)), 5.0)


def test_distance_zero():
    """distance from a point to itself is 0."""
    assert np.isclose(distance((1, 1), (1, 1)), 0.0)


def test_goal_bearing_east():
    """Goal to the +x direction has bearing 0."""
    assert np.isclose(goal_bearing((0, 0), (1, 0)), 0.0)


def test_goal_bearing_north():
    """Goal to the +y direction has bearing pi/2."""
    assert np.isclose(goal_bearing((0, 0), (0, 1)), np.pi / 2)


def test_heading_error_zero_when_aligned():
    """Heading equal to target gives zero error."""
    assert np.isclose(heading_error(0.5, 0.5), 0.0, atol=1e-12)


def test_heading_error_wraps():
    """Error takes the short way around: 0 vs 2*pi ~ 0, not 2*pi."""
    assert np.isclose(heading_error(0.0, 2 * np.pi), 0.0, atol=1e-9)


def test_heading_error_signed():
    """Target to the left (CCW) of heading gives positive error."""
    err = heading_error(0.0, np.pi / 2)
    assert err > 0 and np.isclose(err, np.pi / 2)


def test_relative_goal_bearing_ahead():
    """Robot facing the goal has relative bearing 0."""
    brg = relative_goal_bearing(theta=0.0, position=(0, 0), goal=(1, 0))
    assert np.isclose(brg, 0.0, atol=1e-12)


def test_relative_goal_bearing_behind():
    """Goal directly behind robot has relative bearing ~pi."""
    brg = relative_goal_bearing(theta=0.0, position=(0, 0), goal=(-1, 0))
    assert np.isclose(abs(brg), np.pi, atol=1e-9)


def test_geometry_rejects_bad_point():
    """A point without exactly 2 elements must raise ValueError."""
    with pytest.raises(ValueError):
        distance((0, 0, 0), (1, 1))