"""Guard full PPO launcher ordering and safe default parallelism."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_amr4wd_full.cmd"


def test_full_training_requires_motion_and_random_policy_proofs_first() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    manual = source.index("manual_amr4wd_motion_test.py")
    smoke = source.index("isaac_lab_smoke.py")
    training = source.index("train_isaac_lab_goal.py")
    assert manual < smoke < training
    assert source.count("if errorlevel 1 exit /b 1") >= 2


def test_full_training_defaults_to_remote_safe_16_environments() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'if "%NUM_ENVS%"=="" set "NUM_ENVS=16"' in source
    assert "--num_envs %NUM_ENVS%" in source

