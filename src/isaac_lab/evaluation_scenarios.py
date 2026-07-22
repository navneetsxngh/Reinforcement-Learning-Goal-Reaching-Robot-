"""Deterministic acceptance scenarios for AMR4WD Isaac Lab evaluation.

Module uses only Python standard library, so scenario contracts can be tested on
machines without Isaac Sim. Runtime conversion to tensors happens in evaluator.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


MAX_OBSTACLES = 6
OBSERVATION_DIM = 13


@dataclass(frozen=True)
class EvaluationScenario:
    """Complete repeatable environment state for one acceptance test."""

    name: str
    seed: int
    start_xy: tuple[float, float]
    start_yaw_rad: float
    goal_xy: tuple[float, float]
    obstacle_centers_xy: tuple[tuple[float, float], ...]
    obstacle_active: tuple[bool, ...]
    category: str = "nominal"
    motor_strength: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    action_lag_alpha: float = 0.60
    observation_bias: tuple[float, ...] = (0.0,) * OBSERVATION_DIM
    friction: float = 0.45

    def validate(self, arena_half_extent: float = 4.0) -> None:
        """Reject malformed or unsafe scenario definitions before simulation."""
        if not self.name.strip():
            raise ValueError("scenario name cannot be empty")
        if self.category not in {"nominal", "stress", "robustness", "obstacle"}:
            raise ValueError(f"unsupported scenario category: {self.category}")
        if len(self.obstacle_centers_xy) != MAX_OBSTACLES:
            raise ValueError(f"expected {MAX_OBSTACLES} obstacle centers")
        if len(self.obstacle_active) != MAX_OBSTACLES:
            raise ValueError(f"expected {MAX_OBSTACLES} obstacle flags")
        if len(self.observation_bias) != OBSERVATION_DIM:
            raise ValueError(f"expected {OBSERVATION_DIM} observation-bias values")
        if len(self.motor_strength) != 4:
            raise ValueError("expected four motor-strength values")
        if not all(-arena_half_extent < value < arena_half_extent for value in (*self.start_xy, *self.goal_xy)):
            raise ValueError("start and goal must remain inside arena")
        if not -math.pi <= self.start_yaw_rad <= math.pi:
            raise ValueError("start yaw must be in [-pi, pi]")
        if not 0.0 <= self.action_lag_alpha < 1.0:
            raise ValueError("action_lag_alpha must be in [0, 1)")
        if self.friction <= 0.0:
            raise ValueError("friction must be positive")
        if any(value <= 0.0 for value in self.motor_strength):
            raise ValueError("motor strengths must be positive")


def _inactive_centers() -> tuple[tuple[float, float], ...]:
    return ((0.0, 0.0),) * MAX_OBSTACLES


def required_acceptance_scenarios(seed_base: int = 91_000) -> list[EvaluationScenario]:
    """Return named scenarios required by project acceptance specification."""
    bias = (0.012, -0.008, 0.004, 0.006, -0.005, 0.01, -0.01, 0.005, 0.0, 0.008, -0.006, 0.004, -0.003)
    scenarios = [
        EvaluationScenario(
            name="easy_nearby_goal",
            seed=seed_base,
            start_xy=(-1.0, 0.0),
            start_yaw_rad=0.0,
            goal_xy=(0.8, 0.0),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="stress",
        ),
        EvaluationScenario(
            name="goal_behind_robot",
            seed=seed_base + 1,
            start_xy=(0.5, 0.0),
            start_yaw_rad=0.0,
            goal_xy=(-1.8, 0.0),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="stress",
        ),
        EvaluationScenario(
            name="long_distance_goal",
            seed=seed_base + 2,
            start_xy=(-2.9, -2.4),
            start_yaw_rad=0.65,
            goal_xy=(2.8, 2.4),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="stress",
        ),
        EvaluationScenario(
            name="start_near_boundary",
            seed=seed_base + 3,
            start_xy=(3.35, 0.5),
            start_yaw_rad=math.pi,
            goal_xy=(1.0, 0.5),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="stress",
        ),
        random_unseen_scenario(
            seed_base + 4,
            name="random_start_heading_target",
            include_obstacles=True,
            category="obstacle",
        ),
        EvaluationScenario(
            name="mild_dynamics_variation",
            seed=seed_base + 5,
            start_xy=(-2.0, -0.8),
            start_yaw_rad=0.25,
            goal_xy=(2.2, 1.0),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="robustness",
            motor_strength=(0.90, 1.08, 0.93, 1.05),
            action_lag_alpha=0.72,
            friction=0.60,
        ),
        EvaluationScenario(
            name="mild_observation_noise",
            seed=seed_base + 6,
            start_xy=(-1.8, 1.2),
            start_yaw_rad=-0.35,
            goal_xy=(2.0, -1.0),
            obstacle_centers_xy=_inactive_centers(),
            obstacle_active=(False,) * MAX_OBSTACLES,
            category="robustness",
            observation_bias=bias,
        ),
        EvaluationScenario(
            name="obstacle_blocking_direct_path",
            seed=seed_base + 7,
            start_xy=(-2.5, 0.0),
            start_yaw_rad=0.0,
            goal_xy=(2.5, 0.0),
            obstacle_centers_xy=((0.0, 0.0), (1.3, 1.2), (-1.2, -1.4), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            obstacle_active=(True, True, True, False, False, False),
            category="obstacle",
        ),
    ]
    for scenario in scenarios:
        scenario.validate()
    return scenarios


def random_unseen_scenario(
    seed: int,
    name: str | None = None,
    *,
    include_obstacles: bool = True,
    category: str | None = None,
) -> EvaluationScenario:
    """Build deterministic unseen scenario without global random-state mutation."""
    generator = random.Random(seed)
    margin = 3.1
    start = (generator.uniform(-margin, margin), generator.uniform(-margin, margin))
    goal = (generator.uniform(-margin, margin), generator.uniform(-margin, margin))
    while math.dist(start, goal) < 2.0:
        goal = (generator.uniform(-margin, margin), generator.uniform(-margin, margin))
    obstacle_count = generator.randint(1, MAX_OBSTACLES) if include_obstacles else 0
    centers: list[tuple[float, float]] = []
    active: list[bool] = []
    midpoint = ((start[0] + goal[0]) / 2.0, (start[1] + goal[1]) / 2.0)
    for index in range(MAX_OBSTACLES):
        if index == 0:
            center = (midpoint[0] + generator.uniform(-0.35, 0.35), midpoint[1] + generator.uniform(-0.35, 0.35))
        else:
            center = (generator.uniform(-2.8, 2.8), generator.uniform(-2.8, 2.8))
        for _ in range(64):
            if math.dist(center, start) > 0.95 and math.dist(center, goal) > 0.95:
                break
            center = (generator.uniform(-2.8, 2.8), generator.uniform(-2.8, 2.8))
        centers.append(center)
        active.append(index < obstacle_count)
    scenario = EvaluationScenario(
        name=name or f"random_unseen_{seed}",
        seed=seed,
        start_xy=start,
        start_yaw_rad=generator.uniform(-math.pi, math.pi),
        goal_xy=goal,
        obstacle_centers_xy=tuple(centers),
        obstacle_active=tuple(active),
        category=category or ("obstacle" if include_obstacles else "nominal"),
        motor_strength=tuple(generator.uniform(0.9, 1.1) for _ in range(4)),
        action_lag_alpha=generator.uniform(0.55, 0.72),
        observation_bias=tuple(generator.gauss(0.0, 0.005) for _ in range(OBSERVATION_DIM)),
        friction=generator.uniform(0.30, 0.65),
    )
    scenario.validate()
    return scenario
