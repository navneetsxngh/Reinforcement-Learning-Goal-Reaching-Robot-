"""Tests for src.rendering. Expected: record + render returns a Figure (Agg-safe)."""
import matplotlib
matplotlib.use("Agg")  # headless backend before importing pyplot via renderer

import numpy as np
import pytest

from src.rendering import TrajectoryRenderer


def test_render_returns_figure():
    """render() after record() returns a matplotlib Figure without raising."""
    r = TrajectoryRenderer(arena_width=5.0, arena_height=5.0)
    r.set_goal(np.array([4.0, 4.0]))
    r.record(np.array([0.0, 0.0, 0.0]))
    r.record(np.array([1.0, 0.5, 0.1]))
    fig = r.render(title="test")
    assert fig is not None
    r.close()


def test_reset_clears_path():
    """reset() clears recorded path so a new episode starts empty."""
    r = TrajectoryRenderer(arena_width=5.0, arena_height=5.0)
    r.record(np.array([0.0, 0.0, 0.0]))
    r.reset()
    # After reset, rendering still works (empty path) without error.
    fig = r.render()
    assert fig is not None
    r.close()


def test_rejects_nonpositive_arena():
    """Non-positive arena dimensions must raise ValueError."""
    with pytest.raises(ValueError):
        TrajectoryRenderer(arena_width=0.0, arena_height=5.0)


def test_save_creates_file(tmp_path):
    """save() writes an image file to the given path."""
    r = TrajectoryRenderer(arena_width=5.0, arena_height=5.0)
    r.set_goal(np.array([3.0, 3.0]))
    r.record(np.array([0.0, 0.0, 0.0]))
    out = tmp_path / "traj.png"
    r.save(str(out))
    assert out.exists()
    r.close()