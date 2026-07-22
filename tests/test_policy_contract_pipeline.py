"""Static gates ensuring no Isaac checkpoint bypasses body-twist semantics."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _source(relative: str) -> str:
    source = (ROOT / relative).read_text(encoding="utf-8")
    ast.parse(source)
    return source


def test_training_writes_body_twist_contract_before_runner_creation() -> None:
    source = _source("scripts/train_isaac_lab_goal.py")
    write_index = source.index("write_policy_contract_sidecar(")
    runner_index = source.index("runner = OnPolicyRunner(")
    assert write_index < runner_index
    assert '"action_contract_version": ACTION_CONTRACT_VERSION' in source
    assert "action_contract_version=ACTION_CONTRACT_VERSION" in source


def test_evaluation_rejects_checkpoint_before_environment_creation() -> None:
    source = _source("scripts/evaluate_isaac_lab_goal.py")
    validate_index = source.index("validate_checkpoint_policy_contract(")
    environment_index = source.index("base_env = AMR4WDNavigationEnv(")
    assert validate_index < environment_index
    assert "ACTION_CONTRACT_VERSION" in source
    assert '"checkpoint_policy_contract": policy_contract' in source


def test_export_and_direct_actor_loading_cannot_skip_contract_validation() -> None:
    source = _source("scripts/export_isaac_lab_policy.py")
    function = source.index("def build_actor_from_checkpoint(")
    validation = source.index("validate_checkpoint_policy_contract(", function)
    load = source.index("torch.load(", function)
    assert function < validation < load
    assert '"action_contract_version": ACTION_CONTRACT_VERSION' in source


def test_ros_torchscript_load_validates_export_metadata_first() -> None:
    source = _source("src/ros2/policy_node.py")
    function = source.index("def load_model(")
    validation = source.index("validate_exported_policy_metadata(", function)
    load = source.index("torch.jit.load(", function)
    assert function < validation < load
