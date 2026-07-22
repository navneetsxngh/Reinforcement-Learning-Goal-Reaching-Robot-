"""Vectorized geometry for AMR4WD obstacle observations and collision checks."""

from __future__ import annotations

import math

import torch


RAY_ANGLES_RAD = (
    0.0,
    math.pi / 4.0,
    math.pi / 2.0,
    3.0 * math.pi / 4.0,
    math.pi,
    -3.0 * math.pi / 4.0,
    -math.pi / 2.0,
    -math.pi / 4.0,
)


def rectangle_collision_mask(
    positions_xy: torch.Tensor,
    obstacle_centers_xy: torch.Tensor,
    obstacle_sizes_xy: torch.Tensor,
    active_mask: torch.Tensor,
    robot_radius_m: float,
) -> torch.Tensor:
    """Check circular robot footprints against per-environment rectangles.

    Shapes: positions ``(N,2)``, centers/sizes ``(N,K,2)``, active ``(N,K)``.
    """
    if positions_xy.ndim != 2 or positions_xy.shape[1] != 2:
        raise ValueError("positions_xy must have shape (N, 2)")
    if obstacle_centers_xy.shape != obstacle_sizes_xy.shape or obstacle_centers_xy.ndim != 3:
        raise ValueError("obstacle centers and sizes must have shape (N, K, 2)")
    if active_mask.shape != obstacle_centers_xy.shape[:2]:
        raise ValueError("active_mask must have shape (N, K)")
    half = obstacle_sizes_xy / 2.0
    delta = positions_xy[:, None, :] - obstacle_centers_xy
    outside = torch.clamp(torch.abs(delta) - half, min=0.0)
    distance_sq = torch.sum(outside * outside, dim=-1)
    return torch.any(active_mask & (distance_sq <= robot_radius_m**2), dim=1)


def range_observations(
    positions_xy: torch.Tensor,
    yaw: torch.Tensor,
    obstacle_centers_xy: torch.Tensor,
    obstacle_sizes_xy: torch.Tensor,
    active_mask: torch.Tensor,
    max_range_m: float,
) -> torch.Tensor:
    """Return eight normalized axis-aligned rectangle ray ranges in ``[0,1]``."""
    if yaw.shape != positions_xy.shape[:1]:
        raise ValueError("yaw must have shape (N,)")
    angles = torch.as_tensor(RAY_ANGLES_RAD, device=positions_xy.device, dtype=positions_xy.dtype)
    world_angles = yaw[:, None] + angles[None, :]
    directions = torch.stack((torch.cos(world_angles), torch.sin(world_angles)), dim=-1)
    epsilon = torch.finfo(positions_xy.dtype).eps * 16.0
    directions = torch.where(directions.abs() < epsilon, torch.full_like(directions, epsilon), directions)

    minimum = obstacle_centers_xy - obstacle_sizes_xy / 2.0
    maximum = obstacle_centers_xy + obstacle_sizes_xy / 2.0
    origin = positions_xy[:, None, None, :]
    direction = directions[:, :, None, :]
    entry = (minimum[:, None, :, :] - origin) / direction
    exit_ = (maximum[:, None, :, :] - origin) / direction
    near = torch.minimum(entry, exit_).amax(dim=-1)
    far = torch.maximum(entry, exit_).amin(dim=-1)
    valid = active_mask[:, None, :] & (far >= torch.clamp(near, min=0.0)) & (far >= 0.0)
    distances = torch.where(valid, torch.clamp(near, min=0.0), torch.full_like(near, max_range_m))
    return torch.clamp(distances.amin(dim=2), max=max_range_m) / max_range_m
