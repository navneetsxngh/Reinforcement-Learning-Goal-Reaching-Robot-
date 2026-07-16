"""Tests for the src.isaac_lab scaffold. Importable without Isaac Lab installed.

These check config validation, the task descriptor, and the shared observation
parity helper. No Isaac Lab / Isaac Sim import is triggered.
"""
import numpy as np
import pytest

from src.config import EnvConfig, RobotParams
from src.isaac_lab.config import (
    IsaacProjectConfig,
    IsaacSceneConfig,
    IsaacTaskConfig,
    IsaacTrainingConfig,
)
from src.isaac_lab.goal_reaching_task import (
    TaskDescriptor,
    build_observation_context,
    build_observation_from_state,
    task_descriptor,
)
from src.observations import build_observation


def test_config_defaults_and_validation():
    """Default Isaac config builds and has sane defaults (num_envs>0, control_dt)."""
    cfg = IsaacProjectConfig()
    assert cfg.scene.num_envs > 0
    assert cfg.scene.control_dt == pytest.approx(cfg.scene.sim_step * cfg.scene.control_decimation)


def test_scene_config_rejects_bad_values():
    """Non-positive arena, num_envs, sim_step, or decimation<1 raise ValueError."""
    with pytest.raises(ValueError):
        IsaacSceneConfig(arena_width=0.0)
    with pytest.raises(ValueError):
        IsaacSceneConfig(num_envs=0)
    with pytest.raises(ValueError):
        IsaacSceneConfig(sim_step=0.0)
    with pytest.raises(ValueError):
        IsaacSceneConfig(control_decimation=0)


def test_task_config_rejects_bad_values():
    """Non-positive threshold or max_steps raise ValueError."""
    with pytest.raises(ValueError):
        IsaacTaskConfig(goal_reach_threshold=0.0)
    with pytest.raises(ValueError):
        IsaacTaskConfig(max_steps=0)


def test_training_config_rejects_bad_gamma():
    """gamma must be in (0, 1]."""
    with pytest.raises(ValueError):
        IsaacTrainingConfig(gamma=0.0)
    with pytest.raises(ValueError):
        IsaacTrainingConfig(gamma=1.5)


def test_task_descriptor_shape():
    """TaskDescriptor reports observation_dim=5 and action_dim=2."""
    desc = task_descriptor()
    assert isinstance(desc, TaskDescriptor)
    assert desc.observation_dim == 5
    assert desc.action_dim == 2


def test_observation_context_matches_local_env():
    """build_observation_context scales with arena + robot limits."""
    cfg = IsaacProjectConfig()
    ctx = build_observation_context(cfg)
    assert ctx.arena_width == cfg.scene.arena_width
    assert ctx.v_max == cfg.robot.v_max


def test_build_observation_from_state_matches_shared():
    """The Isaac task's observation helper is identical to src.observations.build_observation."""
    cfg = IsaacProjectConfig()
    ctx = build_observation_context(cfg)
    state = np.array([1.0, 2.0, 0.5])
    goal = np.array([4.0, 1.0])
    direct = build_observation(state, goal, 0.2, -0.3, ctx)
    via_task = build_observation_from_state(state, goal, 0.2, -0.3, ctx)
    assert np.allclose(via_task, direct)


def test_build_environment_requires_isaac_lab():
    """build_environment raises ImportError when Isaac Lab is not installed locally."""
    from src.isaac_lab.goal_reaching_task import build_environment

    with pytest.raises(ImportError):
        build_environment(IsaacProjectConfig(), headless=True)