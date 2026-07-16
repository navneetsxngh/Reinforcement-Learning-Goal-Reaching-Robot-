"""Tests for src.evaluation. Expected: metric math on a stub env + callable policy."""
import json

import numpy as np
import pytest

from src.evaluation import evaluate_policy, save_csv, save_json


class _StubEnv:
    """Minimal Gymnasium-like env for testing metrics without heavy deps.

    Episode: 3 steps, robot moves straight toward goal and reaches it on step 3.
    """

    def __init__(self) -> None:
        self._step = 0
        self._state = np.zeros(3)
        self._goal = np.array([0.3, 0.0])

    def reset(self, seed=None):
        self._step = 0
        self._state = np.array([0.0, 0.0, 0.0])
        info = {"start": self._state[:2].copy(), "goal": self._goal.copy()}
        return np.zeros(5, dtype=np.float32), info

    def step(self, action):
        self._step += 1
        self._state = np.array([0.1 * self._step, 0.0, 0.0])
        reached = self._step >= 3
        terminated = reached
        truncated = False
        obs = np.zeros(5, dtype=np.float32)
        reward = 1.0 if reached else 0.0
        info = {"reached": reached, "collided": False}
        return obs, reward, terminated, truncated, info


def _stub_policy(obs):
    """Always command a small forward velocity."""
    return np.array([0.1, 0.0], dtype=np.float32)


def test_success_rate_one():
    """Stub reaches goal every episode -> success_rate == 1.0."""
    metrics = evaluate_policy(_stub_policy, _StubEnv(), n_episodes=5, seed=0)
    assert metrics["success_rate"] == 1.0
    assert metrics["collision_rate"] == 0.0


def test_mean_episode_length():
    """Stub reaches in 3 steps -> mean_episode_length == 3.0."""
    metrics = evaluate_policy(_stub_policy, _StubEnv(), n_episodes=4, seed=0)
    assert np.isclose(metrics["mean_episode_length"], 3.0)


def test_path_efficiency_le_one():
    """Path efficiency (straight/actual) is <= 1 for a non-straight path."""
    metrics = evaluate_policy(_stub_policy, _StubEnv(), n_episodes=3, seed=0)
    assert metrics["path_efficiency"] <= 1.0 + 1e-9


def test_save_json_roundtrip(tmp_path):
    """save_json writes a valid JSON file with the metric keys."""
    metrics = {"success_rate": 1.0, "mean_reward": 5.0}
    out = tmp_path / "m.json"
    save_json(metrics, str(out))
    assert json.loads(out.read_text())["success_rate"] == 1.0


def test_save_csv_roundtrip(tmp_path):
    """save_csv writes a header row and a values row."""
    metrics = {"success_rate": 1.0, "collision_rate": 0.0}
    out = tmp_path / "m.csv"
    save_csv(metrics, str(out))
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2


def test_rejects_nonpositive_episodes():
    """n_episodes <= 0 must raise ValueError."""
    with pytest.raises(ValueError):
        evaluate_policy(_stub_policy, _StubEnv(), n_episodes=0)