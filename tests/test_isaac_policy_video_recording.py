"""CPU-only source gates for Isaac Lab policy video recording."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "record_isaac_lab_policy.py"


def _source() -> str:
    source = SCRIPT.read_text(encoding="utf-8")
    ast.parse(source)
    return source


def test_video_script_enables_cameras_before_app_launcher() -> None:
    """Headless rgb_array recording needs cameras enabled at app launch."""
    source = _source()
    enable_index = source.index("args.enable_cameras = True")
    launch_index = source.index("app_launcher = AppLauncher(args)")
    assert enable_index < launch_index


def test_video_script_follows_official_record_video_wrapper_order() -> None:
    """Gym task and RecordVideo must precede Isaac's RSL-RL wrapper."""
    source = _source()
    make_index = source.index("gym_environment = gym.make(")
    record_index = source.index("gym_environment = gym.wrappers.RecordVideo(")
    rsl_index = source.index("environment = RslRlVecEnvWrapper(")
    assert make_index < record_index < rsl_index
    assert 'render_mode="rgb_array"' in source
    assert "step_trigger=lambda step: step == 0" in source
    assert "disable_logger=True" in source
    assert "env_cfg.scene.num_envs = 1" in source


def test_video_script_rejects_incompatible_checkpoint_before_environment() -> None:
    """Historical action-contract checkpoints cannot reach Gym creation."""
    source = _source()
    validation = source.index("validate_checkpoint_policy_contract(checkpoint)")
    environment = source.index("gym_environment = gym.make(")
    assert validation < environment
    assert "ACTION_CONTRACT_VERSION" in source


def test_video_script_fails_closed_on_missing_or_invalid_mp4() -> None:
    """Success evidence requires exactly one substantial MP4 with ftyp header."""
    source = _source()
    for required in (
        'run_dir.rglob("*.mp4")',
        "len(candidates) != 1",
        "size < minimum_bytes",
        'b"ftyp" not in header',
        '"passed": True',
        '"video_sha256": _sha256(video)',
        '"mp4_ftyp_header_verified": True',
        '"passed": False',
    ):
        assert required in source
    close_index = source.index("environment.close()")
    verify_index = source.index("video = _verified_single_mp4(")
    assert close_index < verify_index


def test_video_script_runs_only_one_bounded_policy_episode() -> None:
    """Recording must stop on done or configured/max-episode length."""
    source = _source()
    assert "episode_step_limit = min(args.video_length, int(base_env.max_episode_length))" in source
    assert "for step_index in range(episode_step_limit):" in source
    assert "if bool(dones[0].detach().cpu().item()):" in source
    assert "episode_ended = True" in source
    assert '"episode_success": episode_success' in source
    assert '"episode_collision": episode_collision' in source
    assert '"episode_timeout": episode_timeout' in source
    assert '"final_distance_m": final_distance_m' in source


def test_video_script_supports_stress_random_and_clear_demo_layouts() -> None:
    """Demo mode must not weaken default maximum-obstacle acceptance evidence."""
    source = _source()
    assert 'choices=("maximum", "random", "none")' in source
    assert 'default="maximum"' in source
    assert 'env_cfg.force_max_obstacles = args.obstacle_mode == "maximum"' in source
    assert 'env_cfg.max_obstacles = 0' in source
