"""Tests for src.config. Expected: defaults valid, bad values raise ValueError."""
import pytest

from src.config import (
    DomainRandomizationConfig,
    EnvConfig,
    ProjectConfig,
    PyBulletConfig,
    RewardConfig,
    TrainingConfig,
)
from src.kinematics import RobotParams


def test_env_config_defaults_valid():
    """Default EnvConfig should construct with sensible arena size and step limit."""
    cfg = EnvConfig()
    assert cfg.arena_width > 0
    assert cfg.max_steps > 0
    assert cfg.goal_reach_threshold > 0


def test_env_config_rejects_nonpositive_arena():
    """Zero or negative arena dimension must raise ValueError."""
    with pytest.raises(ValueError):
        EnvConfig(arena_width=0.0)


def test_env_config_rejects_bad_render_mode():
    """Unsupported render_mode must raise ValueError."""
    with pytest.raises(ValueError):
        EnvConfig(render_mode="opengl")


def test_reward_config_signs():
    """Goal bonus positive, step and collision penalties non-positive."""
    cfg = RewardConfig()
    assert cfg.goal_bonus > 0
    assert cfg.step_penalty <= 0
    assert cfg.collision_penalty < 0


def test_reward_config_rejects_positive_step_penalty():
    """A positive step penalty (rewarding loitering) must raise."""
    with pytest.raises(ValueError):
        RewardConfig(step_penalty=0.5)


def test_training_config_defaults():
    """Default training config uses PPO + MlpPolicy and positive timesteps."""
    cfg = TrainingConfig()
    assert cfg.algo == "PPO"
    assert cfg.policy == "MlpPolicy"
    assert cfg.total_timesteps > 0


def test_training_config_rejects_non_ppo():
    """Only PPO is implemented; other algos must raise."""
    with pytest.raises(ValueError):
        TrainingConfig(algo="DQN")


def test_dr_config_disabled_by_default():
    """All domain randomization flags default to False (clean training)."""
    cfg = DomainRandomizationConfig()
    assert not cfg.enable_sensor_noise
    assert not cfg.enable_action_delay
    assert not cfg.enable_motor_mismatch
    assert not cfg.enable_wheel_slip
    assert not cfg.enable_friction_variation


def test_dr_config_rejects_out_of_range():
    """Gain/slip/friction ranges must be in [0, 1]."""
    with pytest.raises(ValueError):
        DomainRandomizationConfig(motor_gain_range=1.5)


def test_pybullet_config_defaults():
    """PyBullet config uses canonical AMR4WD URDF and positive time step."""
    cfg = PyBulletConfig()
    assert cfg.urdf_path == "assets/amr4wd_research_platform.urdf"
    assert cfg.time_step > 0


def test_project_config_aggregates():
    """ProjectConfig aggregates all sub-configs and reuses RobotParams."""
    cfg = ProjectConfig()
    assert isinstance(cfg.robot, RobotParams)
    assert isinstance(cfg.env, EnvConfig)
    assert isinstance(cfg.reward, RewardConfig)
    assert isinstance(cfg.training, TrainingConfig)
    assert isinstance(cfg.domain_randomization, DomainRandomizationConfig)
    assert isinstance(cfg.pybullet, PyBulletConfig)
