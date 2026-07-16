"""Matplotlib trajectory renderer for the goal-reaching environment.

Agg-safe: creates figures with pyplot but does not force a GUI window, so it
works in headless notebooks and remote training. The environment calls
record() each step and render()/save() at episode end.
"""
from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


class TrajectoryRenderer:
    """Records and draws the robot path, goal, and arena.

    Attributes:
        arena_width: arena width in meters (for drawing the boundary box).
        arena_height: arena height in meters.
    """

    def __init__(self, arena_width: float, arena_height: float) -> None:
        if arena_width <= 0 or arena_height <= 0:
            raise ValueError("arena dimensions must be positive")
        self.arena_width = float(arena_width)
        self.arena_height = float(arena_height)
        self._path: list[np.ndarray] = []
        self._goal: np.ndarray | None = None
        self._fig = None

    def reset(self) -> None:
        """Clear recorded path and goal; call on environment reset."""
        self._path = []
        self._goal = None

    def set_goal(self, goal: Sequence[float]) -> None:
        """Store the goal position (x, y) for drawing."""
        arr = np.asarray(goal, dtype=float).ravel()
        if arr.size != 2:
            raise ValueError("goal must have 2 elements")
        self._goal = arr.copy()

    def record(self, state: Sequence[float]) -> None:
        """Record one robot state [x, y, theta]. Only x, y are drawn."""
        arr = np.asarray(state, dtype=float).ravel()
        if arr.size < 2:
            raise ValueError("state must have at least [x, y]")
        self._path.append(arr[:2].copy())

    def render(self, title: str = "Robot trajectory") -> "plt.Figure":
        """Build and return the matplotlib Figure with arena, path, goal, robot pose.

        Does not call plt.show(); caller decides whether to display or save.
        """
        fig, ax = plt.subplots(figsize=(5, 5))
        # Arena boundary box from (0,0) to (width, height).
        ax.add_patch(plt.Rectangle((0, 0), self.arena_width, self.arena_height,
                                   fill=False, edgecolor="black", linewidth=1.5))
        path = np.array(self._path) if self._path else np.empty((0, 2))
        if path.size:
            ax.plot(path[:, 0], path[:, 1], "-o", markersize=3, label="path")
            # Robot pose arrow from last recorded point using heading theta.
            last = self._path[-1]
            if len(last) >= 3:
                theta = float(last[2])
                ax.arrow(last[0], last[1],
                         0.2 * np.cos(theta), 0.2 * np.sin(theta),
                         head_width=0.08, color="blue", label="heading")
        if self._goal is not None:
            ax.plot(self._goal[0], self._goal[1], "g*", markersize=15, label="goal")
        ax.set_xlim(-0.5, self.arena_width + 0.5)
        ax.set_ylim(-0.5, self.arena_height + 0.5)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        # An empty path and no goal produce no labelled artists. In that case,
        # skip the legend instead of emitting a Matplotlib warning.
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right")
        self._fig = fig
        return fig

    def save(self, path: str) -> None:
        """Render to a file. Requires record() data; creates the figure first."""
        fig = self._fig if self._fig is not None else self.render()
        fig.savefig(path, dpi=100, bbox_inches="tight")

    def close(self) -> None:
        """Close the figure to free memory; safe to call multiple times."""
        if self._fig is not None:
            plt.close(self._fig)
            self._fig = None
