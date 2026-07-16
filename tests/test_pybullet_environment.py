"""Tests for src.pybullet_environment. Importable without pybullet installed.

These tests check structure, spaces, and configuration WITHOUT connecting to the
pybullet physics server. Full physics tests require pybullet + the URDF and are
marked separately so they can be skipped on machines without pybullet.
"""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from src.config import EnvConfig, ProjectConfig, PyBulletConfig, RewardConfig
from src.pybullet_environment import PyBulletGoalEnv


def test_class_importable_without_pybullet():
    """PyBulletGoalEnv class can be imported even if pybullet is not installed."""
    assert hasattr(PyBulletGoalEnv, "reset")
    assert hasattr(PyBulletGoalEnv, "step")
    assert hasattr(PyBulletGoalEnv, "close")


def test_spaces_match_base_env():
    """Observation shape (5,) and action shape (2,) match GoalReachingEnv."""
    env = PyBulletGoalEnv()
    assert env.observation_space.shape == (5,)
    assert env.action_space.shape == (2,)
    # Action limits from spec: v in [-0.5,0.5], omega in [-1,1].
    assert np.isclose(env.action_space.low[0], -0.5)
    assert np.isclose(env.action_space.high[0], 0.5)
    assert np.isclose(env.action_space.low[1], -1.0)
    assert np.isclose(env.action_space.high[1], 1.0)


def test_observation_context_matches_arena_and_robot():
    """The env builds an ObservationContext scaled to arena size and velocity limits."""
    env = PyBulletGoalEnv(
        env_config=EnvConfig(arena_width=6.0, arena_height=4.0),
    )
    assert env._obs_context.arena_width == 6.0
    assert env._obs_context.arena_height == 4.0
    assert np.isclose(env._obs_context.diagonal, np.hypot(6.0, 4.0))


def test_step_before_reset_raises():
    """Calling step() before reset() raises RuntimeError (not a fake result).

    We never connect physics here, so step() must refuse rather than silently
    return garbage. reset() is not called, so no pybullet connection is made.
    """
    env = PyBulletGoalEnv()
    with pytest.raises(RuntimeError):
        env.step(np.array([0.1, 0.0], dtype=np.float32))


def test_invalid_render_mode_rejected():
    """render_mode must be None or 'human'; anything else raises ValueError."""
    with pytest.raises(ValueError):
        PyBulletGoalEnv(render_mode="matplotlib")  # only GoalReachingEnv uses matplotlib


def test_action_validation_raises_on_wrong_size():
    """step() rejects actions that are not 2-element vectors."""
    env = PyBulletGoalEnv()
    # Bypass the connected-check guard by pretending physics is connected, so we
    # reach the action-size validation instead of the RuntimeError.
    env._connected = True
    with pytest.raises(ValueError):
        env.step(np.array([0.1, 0.0, 0.0], dtype=np.float32))


def test_urdf_path_default_points_to_assets():
    """Default PyBulletConfig points at assets/robot.urdf (now a real file)."""
    cfg = PyBulletConfig()
    assert cfg.urdf_path == "assets/robot.urdf"


def test_substeps_computed_from_dt_and_time_step():
    """One env step covers robot.dt seconds; substeps = round(dt / time_step).

    With defaults dt=0.05 and time_step=0.05, substeps is 1. This is set on
    _connect_physics, so we exercise it via a small env that we then connect by
    faking the pybullet module only if available.
    """
    pytest.importorskip("pybullet")
    env = PyBulletGoalEnv()
    env.reset(seed=0)
    assert env._substeps == max(1, int(round(env.robot.dt / env.pybullet_config.time_step)))
    env.close()


# Full physics smoke test: only runs when pybullet + the URDF are available.
def test_reset_and_step_run_with_pybullet():
    """If pybullet is installed, reset() + a few steps run without raising.

    Skipped automatically when pybullet is missing. This verifies the URDF loads,
    wheel joints are found, and the observation/reward contract holds.
    """
    pytest.importorskip("pybullet")
    from pathlib import Path

    urdf = Path("assets/robot.urdf")
    if not urdf.exists():
        pytest.skip("assets/robot.urdf not found")

    env = PyBulletGoalEnv(render_mode=None)
    obs, info = env.reset(seed=0)
    assert obs.shape == (5,)
    assert "start" in info and "goal" in info
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        assert obs.shape == (5,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        if terminated or truncated:
            break
    env.close()