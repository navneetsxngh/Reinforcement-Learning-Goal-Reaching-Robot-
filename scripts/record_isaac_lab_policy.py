"""Record one deterministic AMR4WD policy episode as verified MP4 evidence.

This follows Isaac Lab 2.3's RSL-RL ``play.py`` video path: enable cameras
before launching the app, construct the Gym task with ``render_mode=rgb_array``,
wrap it with Gymnasium ``RecordVideo``, then apply ``RslRlVecEnvWrapper``.

Run through ``D:\\IsaacLab\\isaaclab.bat -p``. The script fails closed unless
one newly-created MP4 has an MP4 header and exceeds the configured byte floor.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--episode_seed", type=int, default=91000)
parser.add_argument("--video_length", type=int, default=480)
parser.add_argument(
    "--obstacle_mode",
    choices=("maximum", "random", "none"),
    default="maximum",
    help="maximum for stress evidence, random for normal evaluation sampling, none for a clear goal-reaching demo.",
)
parser.add_argument(
    "--output_dir",
    type=Path,
    default=Path("artifacts/evaluation/videos/best_policy"),
    help="Parent directory for a new timestamped recording directory.",
)
parser.add_argument(
    "--report",
    type=Path,
    default=Path("artifacts/evaluation/best_policy_video.json"),
    help="JSON evidence report; PASS is written only after MP4 verification.",
)
parser.add_argument("--minimum_mp4_bytes", type=int, default=10_000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Isaac Lab 2.3 requires cameras at AppLauncher creation time for headless
# rgb_array rendering. This script always records video, so cameras are not
# optional even when the caller omits --enable_cameras.
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import DirectRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from src.isaac_lab import AMR4WD_TASK_ID  # noqa: E402
from src.isaac_lab.deployment_contract import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    validate_checkpoint_policy_contract,
)
from src.isaac_lab.direct_goal_env import AMR4WDNavigationEnv, AMR4WDNavigationEnvCfg  # noqa: E402
from src.isaac_lab.rsl_rl_goal_cfg import AMR4WDPPORunnerCfg  # noqa: E402


def _project_path(path: Path) -> Path:
    """Resolve relative command-line paths from repository root."""
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def _sha256(path: Path) -> str:
    """Return stable SHA-256 for checkpoint and video evidence."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Write a readable report after creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _verified_single_mp4(run_dir: Path, minimum_bytes: int) -> Path:
    """Reject missing, ambiguous, tiny, or non-MP4 recording output."""
    candidates = sorted(path for path in run_dir.rglob("*.mp4") if path.is_file())
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected exactly one newly-recorded MP4 in {run_dir}, found {len(candidates)}"
        )
    video = candidates[0]
    size = video.stat().st_size
    if size < minimum_bytes:
        raise RuntimeError(
            f"recorded MP4 is too small: {video} has {size} bytes; minimum is {minimum_bytes}"
        )
    with video.open("rb") as stream:
        header = stream.read(64)
    if b"ftyp" not in header:
        raise RuntimeError(f"recorded file lacks MP4 ftyp header: {video}")
    return video


def main() -> dict[str, object]:
    """Load one compatible checkpoint, record one episode, and verify MP4."""
    if args.video_length <= 0:
        raise ValueError("--video_length must be positive")
    if args.minimum_mp4_bytes < 1_000:
        raise ValueError("--minimum_mp4_bytes must be at least 1000")

    checkpoint = _project_path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    # Reject historical wheel-effort or dimension-mismatched policies before
    # allocating an Isaac environment or opening a video encoder.
    policy_contract = validate_checkpoint_policy_contract(checkpoint)

    report_path = _project_path(args.report)
    output_root = _project_path(args.output_dir)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"seed_{args.episode_seed}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.episode_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.episode_seed)

    env_cfg = AMR4WDNavigationEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.episode_seed
    env_cfg.force_max_obstacles = args.obstacle_mode == "maximum"
    env_cfg.randomize_full_obstacle_range = args.obstacle_mode == "random"
    if args.obstacle_mode == "none":
        env_cfg.min_obstacles = 0
        env_cfg.max_obstacles = 0
    agent_cfg = AMR4WDPPORunnerCfg()
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    gym_environment = None
    environment = None
    steps_recorded = 0
    episode_ended = False
    episode_success = False
    episode_collision = False
    episode_timeout = False
    episode_boundary_failure = False
    final_distance_m: float | None = None
    total_reward = 0.0
    try:
        gym_environment = gym.make(
            AMR4WD_TASK_ID,
            cfg=env_cfg,
            render_mode="rgb_array",
        )
        base_env = gym_environment.unwrapped
        if not isinstance(base_env, DirectRLEnv) or not isinstance(
            base_env, AMR4WDNavigationEnv
        ):
            raise TypeError(
                f"registered task did not create AMR4WD DirectRLEnv: {type(base_env)!r}"
            )
        episode_step_limit = min(args.video_length, int(base_env.max_episode_length))
        gym_environment = gym.wrappers.RecordVideo(
            gym_environment,
            video_folder=str(run_dir),
            step_trigger=lambda step: step == 0,
            video_length=episode_step_limit,
            name_prefix="amr4wd-best-policy",
            disable_logger=True,
        )
        environment = RslRlVecEnvWrapper(
            gym_environment, clip_actions=agent_cfg.clip_actions
        )
        runner = OnPolicyRunner(
            environment,
            agent_cfg.to_dict(),
            log_dir=None,
            device=agent_cfg.device,
        )
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=base_env.device)
        base_env.reset()
        observations = environment.get_observations()
        for step_index in range(episode_step_limit):
            if not simulation_app.is_running():
                raise RuntimeError("Isaac Sim stopped before recording finished")
            with torch.inference_mode():
                actions = policy(observations)
                observations, rewards, dones, _ = environment.step(actions)
            steps_recorded = step_index + 1
            total_reward += float(rewards[0].detach().cpu().item())
            if bool(dones[0].detach().cpu().item()):
                episode_ended = True
                break
        episode_success = bool(base_env.completed_success[0].detach().cpu().item())
        episode_collision = bool(base_env.completed_collision[0].detach().cpu().item())
        episode_timeout = bool(base_env.completed_timeout[0].detach().cpu().item())
        episode_boundary_failure = bool(
            base_env.completed_boundary_failure[0].detach().cpu().item()
        )
        completed_distance = float(
            base_env.completed_terminal_distance[0].detach().cpu().item()
        )
        if math.isfinite(completed_distance):
            final_distance_m = completed_distance
    finally:
        # Closing RecordVideo is mandatory: encoder finalization writes MP4
        # metadata. Inspecting the file before close can accept a truncated file.
        if environment is not None:
            environment.close()
        elif gym_environment is not None:
            gym_environment.close()

    video = _verified_single_mp4(run_dir, args.minimum_mp4_bytes)
    report: dict[str, object] = {
        "schema_version": 1,
        "passed": True,
        "task_id": AMR4WD_TASK_ID,
        "robot": "amr4wd_research_platform",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "checkpoint_policy_contract": policy_contract,
        "episode_seed": args.episode_seed,
        "num_envs": 1,
        "obstacle_mode": args.obstacle_mode,
        "maximum_obstacles_forced": args.obstacle_mode == "maximum",
        "steps_recorded": steps_recorded,
        "episode_ended": episode_ended,
        "episode_success": episode_success,
        "episode_collision": episode_collision,
        "episode_timeout": episode_timeout,
        "episode_boundary_failure": episode_boundary_failure,
        "final_distance_m": final_distance_m,
        "total_reward": total_reward,
        "recording": {
            "official_pattern": "Isaac Lab 2.3 RSL-RL play.py RecordVideo pattern",
            "enable_cameras_requested": True,
            "headless_requested": bool(args.headless),
            "render_mode": "rgb_array",
            "wrapper": "gymnasium.wrappers.RecordVideo",
            "step_trigger": "step == 0",
            "video_length_requested": args.video_length,
            "video_path": str(video.resolve()),
            "video_bytes": video.stat().st_size,
            "video_sha256": _sha256(video),
            "mp4_ftyp_header_verified": True,
            "minimum_mp4_bytes": args.minimum_mp4_bytes,
        },
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    _write_json(report_path, report)
    print(f"VIDEO_RECORDING_PASS: {video}")
    print(f"Evidence report: {report_path}")
    return report


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        failure_report = {
            "schema_version": 1,
            "passed": False,
            "task_id": AMR4WD_TASK_ID,
            "checkpoint_requested": str(args.checkpoint),
            "episode_seed": args.episode_seed,
            "error": f"{type(error).__name__}: {error}",
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }
        _write_json(_project_path(args.report), failure_report)
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
