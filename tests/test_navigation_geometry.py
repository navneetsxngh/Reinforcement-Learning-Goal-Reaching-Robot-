"""Pure geometry tests for randomized AMR4WD obstacle layouts."""

from __future__ import annotations

import pytest
import torch

from src.isaac_lab.navigation_geometry import range_observations, rectangle_collision_mask


def _layout():
    centers = torch.tensor([[[0.0, 0.0], [2.0, 2.0]]], dtype=torch.float32)
    sizes = torch.tensor([[[1.0, 1.0], [0.5, 0.5]]], dtype=torch.float32)
    active = torch.tensor([[True, False]])
    return centers, sizes, active


def test_collision_uses_only_active_obstacles() -> None:
    centers, sizes, active = _layout()
    points = torch.tensor([[0.7, 0.0]], dtype=torch.float32)
    assert rectangle_collision_mask(points, centers, sizes, active, 0.25).item()
    assert not rectangle_collision_mask(torch.tensor([[2.0, 2.0]]), centers, sizes, active, 0.25).item()


def test_eight_ranges_detect_front_wall() -> None:
    centers, sizes, active = _layout()
    ranges = range_observations(
        torch.tensor([[-1.0, 0.0]]), torch.tensor([0.0]), centers, sizes, active, max_range_m=4.0
    )
    assert ranges.shape == (1, 8)
    assert float(ranges[0, 0]) == pytest.approx(0.5 / 4.0, abs=1e-6)
    assert torch.all((ranges >= 0.0) & (ranges <= 1.0))


def test_bad_shapes_fail_clearly() -> None:
    centers, sizes, active = _layout()
    with pytest.raises(ValueError):
        rectangle_collision_mask(torch.zeros(2), centers, sizes, active, 0.2)
