"""Tests for src.rewards. Expected: each term correct, no reward hacking."""
import numpy as np
import pytest

from src.config import RewardConfig
from src.rewards import compute_reward


def test_progress_positive_when_closer():
    """Moving closer (new < prev) gives positive progress term."""
    total, terms = compute_reward(
        prev_distance=2.0, new_distance=1.5, reached=False, collided=False,
        action=np.array([0.2, 0.0]), prev_action=None, config=RewardConfig(),
    )
    assert terms["progress"] > 0
    assert np.isclose(terms["progress"], 0.5)  # 1.0 * (2.0 - 1.5)


def test_progress_negative_when_farther():
    """Moving away gives negative progress term."""
    _, terms = compute_reward(
        prev_distance=1.0, new_distance=1.5, reached=False, collided=False,
        action=np.array([0.2, 0.0]), prev_action=None, config=RewardConfig(),
    )
    assert terms["progress"] < 0


def test_goal_bonus_only_when_reached():
    """Goal bonus (+10) fires only when reached=True."""
    _, terms_reached = compute_reward(
        1.0, 0.05, reached=True, collided=False,
        action=np.array([0.1, 0.0]), prev_action=None, config=RewardConfig(),
    )
    _, terms_not = compute_reward(
        1.0, 0.05, reached=False, collided=False,
        action=np.array([0.1, 0.0]), prev_action=None, config=RewardConfig(),
    )
    assert np.isclose(terms_reached["goal"], 10.0)
    assert terms_not["goal"] == 0.0


def test_collision_penalty_only_when_collided():
    """Collision penalty (-5) fires only when collided=True."""
    _, terms = compute_reward(
        1.0, 1.0, reached=False, collided=True,
        action=np.array([0.1, 0.0]), prev_action=None, config=RewardConfig(),
    )
    assert np.isclose(terms["collision"], -5.0)


def test_step_penalty_always():
    """Step penalty applied every step regardless of outcome."""
    _, terms = compute_reward(
        1.0, 1.0, reached=False, collided=False,
        action=np.array([0.0, 0.0]), prev_action=None, config=RewardConfig(),
    )
    assert np.isclose(terms["step"], -0.01)


def test_jerk_term_penalizes_action_change():
    """Jerk term penalizes large action changes when jerk_penalty > 0."""
    cfg = RewardConfig(jerk_penalty=0.5)
    _, terms = compute_reward(
        1.0, 1.0, reached=False, collided=False,
        action=np.array([0.4, 0.0]), prev_action=np.array([-0.4, 0.0]),
        config=cfg,
    )
    assert terms["jerk"] < 0


def test_oscillation_nets_zero_progress():
    """Reward hacking sanity: move +0.2 then -0.2 nets ~0 progress (no free reward)."""
    cfg = RewardConfig()
    _, t1 = compute_reward(1.0, 0.8, False, False, np.array([0.2, 0.0]), None, cfg)
    _, t2 = compute_reward(0.8, 1.0, False, False, np.array([-0.2, 0.0]), np.array([0.2, 0.0]), cfg)
    net_progress = t1["progress"] + t2["progress"]
    assert np.isclose(net_progress, 0.0, atol=1e-9)


def test_rejects_negative_distance():
    """Negative distances are invalid and must raise."""
    with pytest.raises(ValueError):
        compute_reward(-1.0, 0.5, False, False, np.array([0.1, 0.0]), None, RewardConfig())