"""Tests for src.training. Requires stable-baselines3 + torch to run fully.

These tests check build_env, the timestep-keyed callback logic, and signatures.
They do NOT invoke training.
"""
import pytest

from src.config import ProjectConfig
from src.environment import GoalReachingEnv
from src.training import build_env, set_seeds, should_trigger


def test_build_env_returns_goal_env():
    """build_env(config) returns a GoalReachingEnv instance."""
    env = build_env(ProjectConfig())
    assert isinstance(env, GoalReachingEnv)


def test_build_env_render_override_none_for_training():
    """build_env with render_mode=None yields an env with no renderer."""
    env = build_env(ProjectConfig(), render_mode=None)
    assert env._renderer is None


def test_set_seeds_is_idempotent():
    """set_seeds runs without error even if torch is not installed."""
    set_seeds(0)  # should not raise
    set_seeds(123)


def test_train_ppo_is_callable():
    """train_ppo exists and is callable (not invoked here)."""
    from src.training import train_ppo

    assert callable(train_ppo)


def test_should_trigger_first_fire_at_every():
    """should_trigger fires exactly when num_timesteps reaches `every`."""
    assert should_trigger(0, 10000, 0) == (False, 0)
    assert should_trigger(9999, 10000, 0) == (False, 0)
    assert should_trigger(10000, 10000, 0) == (True, 10000)


def test_should_trigger_advances_by_every():
    """After firing, the next fire is `every` steps later, not at the next check."""
    fire, last = should_trigger(10000, 10000, 0)
    assert fire and last == 10000
    # 15000 should NOT fire yet (last=10000, next at 20000).
    fire2, last2 = should_trigger(15000, 10000, last)
    assert not fire2 and last2 == 10000
    # 20000 fires and advances to 20000.
    fire3, last3 = should_trigger(20000, 10000, last2)
    assert fire3 and last3 == 20000


def test_should_trigger_rejects_nonpositive_every():
    """A non-positive period must raise ValueError."""
    with pytest.raises(ValueError):
        should_trigger(100, 0, 0)


def test_make_callbacks_frequency_means_env_steps():
    """make_callbacks builds callbacks whose trigger period equals the config value
    in env timesteps (10000), NOT divided by n_steps (which would be ~4).
    """
    from src.training import make_callbacks

    cfg = ProjectConfig()
    callbacks = make_callbacks(cfg)
    assert len(callbacks) == 2
    checkpoint_cb, eval_cb = callbacks
    # The underlying Timed* objects expose the exact env-step period.
    assert checkpoint_cb.timed.save_every_timesteps == cfg.training.checkpoint_freq
    assert eval_cb.timed.eval_every_timesteps == cfg.training.eval_freq
    # 10000 env steps, not ~4 (10000 // 2048).
    assert checkpoint_cb.timed.save_every_timesteps == 10000
    assert eval_cb.timed.eval_every_timesteps == 10000
    # Confirm it is NOT the old call-count formula.
    assert checkpoint_cb.timed.save_every_timesteps != max(
        cfg.training.checkpoint_freq // cfg.training.n_steps, 1
    )