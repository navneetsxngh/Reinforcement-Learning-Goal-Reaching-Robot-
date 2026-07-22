"""Static guardrails for resumable, auditable RSL-RL training."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_tracking_ppo_and_config_are_wired() -> None:
    tracking = (ROOT / "src" / "isaac_lab" / "tracking_ppo.py").read_text(encoding="utf-8")
    config = (ROOT / "src" / "isaac_lab" / "rsl_rl_goal_cfg.py").read_text(encoding="utf-8")
    ast.parse(tracking)
    assert 'losses["kl"]' in tracking
    assert "src.isaac_lab.tracking_ppo:TrackingPPO" in config


def test_training_supports_contract_checked_absolute_target_resume() -> None:
    source = (ROOT / "scripts" / "train_isaac_lab_goal.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert '"--resume_checkpoint"' in source
    assert "validate_checkpoint_policy_contract(resume_checkpoint)" in source
    assert "completed_before_resume = loaded_iteration + 1" in source
    assert "iterations_this_run = agent_cfg.max_iterations - completed_before_resume" in source
    assert 'writer.flush()' in source


def test_exporter_matches_rsl_rl_empirical_normalization_epsilon() -> None:
    source = (ROOT / "scripts" / "export_isaac_lab_policy.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert '"normalization_epsilon"' in source
    assert "self.observation_std + self.normalization_epsilon" in source
