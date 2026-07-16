"""Tests for src.observations. Expected: shape (5,), normalized, consistent."""
import numpy as np
import pytest

from src.observations import (
    ObservationContext,
    build_observation,
    observation_description,
)


def _ctx() -> ObservationContext:
    return ObservationContext(arena_width=5.0, arena_height=5.0, v_max=0.5, omega_max=1.0)


def test_observation_shape_and_dtype():
    """Observation has shape (5,) and dtype float32."""
    obs = build_observation(
        state=[0.0, 0.0, 0.0], goal=[1.0, 0.0],
        linear_velocity=0.0, angular_velocity=0.0, context=_ctx(),
    )
    assert obs.shape == (5,)
    assert obs.dtype == np.float32


def test_observation_at_origin_facing_goal_east():
    """Robot at origin facing +x with goal east: distance 0.2/diag, bearing 0, heading error 0."""
    ctx = _ctx()
    obs = build_observation(
        state=[0.0, 0.0, 0.0], goal=[0.2, 0.0],
        linear_velocity=0.0, angular_velocity=0.0, context=ctx,
    )
    diag = ctx.diagonal
    assert np.isclose(obs[0], 0.2 / diag)
    assert np.isclose(obs[1], 0.0, atol=1e-6)
    assert np.isclose(obs[2], 0.0, atol=1e-6)


def test_velocity_normalization():
    """Linear/angular velocity normalized by v_max/omega_max into [-1, 1]."""
    obs = build_observation(
        state=[0.0, 0.0, 0.0], goal=[1.0, 0.0],
        linear_velocity=0.5, angular_velocity=1.0, context=_ctx(),
    )
    assert np.isclose(obs[3], 1.0)
    assert np.isclose(obs[4], 1.0)


def test_bearing_signed():
    """Goal to the left (CCW) of heading gives positive relative bearing."""
    obs = build_observation(
        state=[0.0, 0.0, 0.0], goal=[0.0, 1.0],
        linear_velocity=0.0, angular_velocity=0.0, context=_ctx(),
    )
    assert obs[1] > 0


def test_distance_in_zero_to_one_range():
    """Normalized distance stays within [0, ~1] for goals inside the arena."""
    ctx = _ctx()
    for goal in ([0.0, 0.0], [5.0, 5.0], [2.5, 0.0]):
        obs = build_observation(
            state=[0.0, 0.0, 0.0], goal=goal,
            linear_velocity=0.0, angular_velocity=0.0, context=ctx,
        )
        assert 0.0 <= obs[0] <= 1.0 + 1e-6


def test_consistent_with_gymnasium_env():
    """GoalReachingEnv._get_obs matches build_observation for the same state."""
    from src.config import EnvConfig, RewardConfig
    from src.environment import GoalReachingEnv

    env = GoalReachingEnv(env_config=EnvConfig(arena_width=5.0, arena_height=5.0),
                          reward_config=RewardConfig())
    env.reset(seed=0)
    env._state = np.array([1.0, 2.0, 0.5])
    env._goal = np.array([4.0, 1.0])
    env._v = 0.2
    env._omega = -0.3
    env_obs = env._get_obs()

    ctx = ObservationContext(arena_width=5.0, arena_height=5.0, v_max=0.5, omega_max=1.0)
    direct = build_observation([1.0, 2.0, 0.5], [4.0, 1.0], 0.2, -0.3, ctx)
    assert np.allclose(env_obs, direct, atol=1e-6)


def test_invalid_context_raises():
    """Non-positive arena or velocity limits must raise ValueError."""
    with pytest.raises(ValueError):
        ObservationContext(arena_width=0.0, arena_height=5.0, v_max=0.5, omega_max=1.0)
    with pytest.raises(ValueError):
        ObservationContext(arena_width=5.0, arena_height=5.0, v_max=0.0, omega_max=1.0)


def test_description_lists_five_elements():
    """observation_description returns one line per observation element."""
    desc = observation_description()
    assert len(desc) == 5