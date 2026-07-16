"""Tests for the scripts/ CLI entry points. Importable without heavy deps.

These check argument parsing and config construction. They do NOT load models,
train, or run simulation. stable_baselines3 / torch / pybullet are not imported.
"""
import sys
from pathlib import Path

import pytest

# Make project root importable so `import scripts.train` works from tests/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_train_script_imports():
    """scripts.train imports without stable_baselines3 installed."""
    import scripts.train as t

    assert callable(t.main)
    assert callable(t.build_config)


def test_train_build_config_overrides():
    """CLI overrides propagate into the ProjectConfig."""
    import scripts.train as t

    class _Args:
        total_timesteps = 50000
        seed = 7
        render = False
        log_dir = None
        model_dir = None

    cfg = t.build_config(_Args())
    assert cfg.training.total_timesteps == 50000
    assert cfg.training.seed == 7


def test_train_build_config_render_sets_env_render_mode():
    """--render sets the env render_mode to matplotlib."""
    import scripts.train as t

    class _Args:
        total_timesteps = None
        seed = None
        render = True
        log_dir = None
        model_dir = None

    cfg = t.build_config(_Args())
    assert cfg.env.render_mode == "matplotlib"


def test_evaluate_script_imports():
    """scripts.evaluate imports without stable_baselines3 installed."""
    import scripts.evaluate as e

    assert callable(e.main)
    assert callable(e.load_model)  # load_model itself imports SB3 lazily


def test_run_pybullet_script_imports():
    """scripts.run_pybullet imports without pybullet installed."""
    import scripts.run_pybullet as r

    assert callable(r.main)
    assert callable(r._load_policy)


def test_export_policy_script_imports():
    """scripts.export_policy imports without torch installed."""
    import scripts.export_policy as x

    assert callable(x.main)


def test_train_parse_args(monkeypatch):
    """--total-timesteps is parsed from argv."""
    import scripts.train as t

    monkeypatch.setattr(sys, "argv", ["train", "--total-timesteps", "12345", "--seed", "3"])
    args = t._parse_args()
    assert args.total_timesteps == 12345
    assert args.seed == 3