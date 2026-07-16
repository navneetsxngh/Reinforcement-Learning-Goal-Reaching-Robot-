"""Tests for src.environment.GoalReachingEnv. Requires gymnasium installed to run."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from src.config import DomainRandomizationConfig, EnvConfig, RewardConfig
from src.environment import GoalReachingEnv
from src.kinematics import RobotParams


def _make_env(
    env_config: EnvConfig | None = None, **kwargs
) -> GoalReachingEnv:
    """Create a test environment, allowing a test to override its configuration."""
    return GoalReachingEnv(
        env_config=env_config or EnvConfig(
            arena_width=5.0,
            arena_height=5.0,
            max_steps=50,
            start_goal_min_distance=1.0,
        ),
        reward_config=RewardConfig(),
        **kwargs,
    )


def test_reset_returns_obs_and_info():
    """reset() returns (obs, info); obs has shape (5,) and is finite."""
    env = _make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (5,)
    assert np.all(np.isfinite(obs))
    assert "start" in info and "goal" in info


def test_reset_seed_deterministic():
    """Same seed reproduces the same start and goal positions."""
    env = _make_env()
    _, info_a = env.reset(seed=42)
    _, info_b = env.reset(seed=42)
    assert np.allclose(info_a["start"], info_b["start"])
    assert np.allclose(info_a["goal"], info_b["goal"])


def test_step_returns_five_tuple():
    """step() returns (obs, reward, terminated, truncated, info) with right types."""
    env = _make_env()
    env.reset(seed=0)
    out = env.step(np.array([0.1, 0.2], dtype=np.float32))
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs.shape == (5,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_goal_reach_terminates():
    """Placing the goal on the robot and stepping reaches it -> terminated."""
    env = _make_env()
    obs, info = env.reset(seed=0)
    # Force goal onto the robot so the next distance check is below threshold.
    env._goal = env._state[:2].copy()
    _, _, terminated, _, step_info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated
    assert step_info["reached"]


def test_wall_collision_terminates():
    """Driving out of the arena triggers collision termination."""
    env = _make_env()
    env.reset(seed=0)
    # Move robot near a wall and point outward; a big step leaves the arena.
    env._state = np.array([4.99, 2.5, 0.0])  # heading +x toward right wall
    env._goal = np.array([2.5, 2.5])  # goal away from wall, irrelevant here
    _, _, terminated, _, step_info = env.step(np.array([0.5, 0.0], dtype=np.float32))
    assert terminated
    assert step_info["collided"]


def test_truncation_at_max_steps():
    """Reaching max_steps with no goal/collision sets truncated=True."""
    env = _make_env(env_config=EnvConfig(
        arena_width=20.0, arena_height=20.0, max_steps=3,
        goal_reach_threshold=0.01, start_goal_min_distance=10.0))
    env.reset(seed=0)
    # Tiny action, big arena: no termination within 3 steps.
    terminated = False
    truncated = False
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(np.array([0.01, 0.0], dtype=np.float32))
    assert not terminated
    assert truncated


def test_action_clipping_applied():
    """An out-of-range action is clipped; the env never exceeds velocity limits."""
    env = _make_env()
    env.reset(seed=0)
    _, _, _, _, _ = env.step(np.array([5.0, 5.0], dtype=np.float32))
    # Internal commanded velocity stored in env._v must be within v_max.
    assert abs(env._v) <= env.robot.v_max + 1e-9
    assert abs(env._omega) <= env.robot.omega_max + 1e-9


def test_action_shape_validation():
    """Wrong-shaped action raises ValueError."""
    env = _make_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.array([0.1, 0.2, 0.3], dtype=np.float32))
