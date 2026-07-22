"""Train PPO on the only Isaac task: AMR4WD randomized-obstacle navigation."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRACE_PATH = ROOT / "reports" / "isaac_lab_training_trace.txt"


def trace(message: str) -> None:
    """Persist progress because scheduled Isaac jobs can lose standard output."""
    with TRACE_PATH.open("a", encoding="utf-8") as trace_file:
        trace_file.write(message + "\n")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_iterations", type=int, default=1600)
parser.add_argument("--seed", type=int, default=20260716)
parser.add_argument(
    "--resume_checkpoint",
    type=Path,
    help="Compatible RSL-RL checkpoint; max_iterations remains the absolute target.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from src.isaac_lab.direct_goal_env import AMR4WDNavigationEnv, AMR4WDNavigationEnvCfg  # noqa: E402
from src.isaac_lab.deployment_contract import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    validate_checkpoint_policy_contract,
    write_policy_contract_sidecar,
)
from src.isaac_lab.rsl_rl_goal_cfg import AMR4WDPPORunnerCfg  # noqa: E402
from src.isaac_lab.training_metrics import (  # noqa: E402
    build_training_evidence_report,
    read_tensorboard_scalars,
    write_training_evidence_report,
)


def main() -> None:
    """Create environment, run PPO, save reproducibility metadata and final checkpoint."""
    trace("main-start")
    torch.manual_seed(args.seed)
    env_cfg = AMR4WDNavigationEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent_cfg = AMR4WDPPORunnerCfg()
    agent_cfg.max_iterations = args.max_iterations
    agent_cfg.seed = args.seed
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = ROOT / "logs" / "isaac_lab_rsl_rl" / agent_cfg.experiment_name / timestamp
    log_dir.mkdir(parents=True, exist_ok=False)
    policy_contract_sidecar = write_policy_contract_sidecar(log_dir)
    trace("before-environment")
    environment = AMR4WDNavigationEnv(cfg=env_cfg)
    trace("after-environment")
    environment = RslRlVecEnvWrapper(environment, clip_actions=agent_cfg.clip_actions)
    trace("after-wrapper")
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    trace("after-runner")

    completed_before_resume = 0
    resume_checkpoint: Path | None = None
    if args.resume_checkpoint is not None:
        resume_checkpoint = args.resume_checkpoint.expanduser().resolve()
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_checkpoint}")
        validate_checkpoint_policy_contract(resume_checkpoint)
        runner.load(str(resume_checkpoint))
        payload = torch.load(
            resume_checkpoint, map_location="cpu", weights_only=False
        )
        loaded_iteration = int(payload["iter"])
        completed_before_resume = loaded_iteration + 1
        runner.current_learning_iteration = completed_before_resume
        trace(f"resumed-after-iteration-{loaded_iteration}")
    iterations_this_run = agent_cfg.max_iterations - completed_before_resume
    if iterations_this_run <= 0:
        raise ValueError(
            "max_iterations must exceed completed checkpoint iterations: "
            f"target={agent_cfg.max_iterations}, completed={completed_before_resume}"
        )

    started = time.perf_counter()
    trace("before-learn")
    runner.learn(num_learning_iterations=iterations_this_run, init_at_random_ep_len=True)
    trace("after-learn")
    final_checkpoint = log_dir / "model_final.pt"
    runner.save(str(final_checkpoint))
    writer = getattr(runner.logger, "writer", None)
    if writer is not None and hasattr(writer, "flush"):
        writer.flush()
    elapsed_seconds = time.perf_counter() - started
    summary = {
        "framework": "Isaac Lab 2.3.2 + Isaac Sim 5.1 + RSL-RL",
        "task": "AMR4WD randomized-obstacle goal navigation",
        "robot": "amr4wd_research_platform",
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "policy_contract_sidecar": str(policy_contract_sidecar),
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "completed_iterations_before_resume": completed_before_resume,
        "iterations_this_run": iterations_this_run,
        "steps_per_env_per_iteration": agent_cfg.num_steps_per_env,
        "environment_steps_this_run": (
            args.num_envs * iterations_this_run * agent_cfg.num_steps_per_env
        ),
        "total_environment_steps": (
            args.num_envs * args.max_iterations * agent_cfg.num_steps_per_env
        ),
        "elapsed_seconds": elapsed_seconds,
        "final_checkpoint": str(final_checkpoint),
        "domain_randomization": {
            "motor_strength": [env_cfg.motor_strength_min, env_cfg.motor_strength_max],
            "independent_wheel_motor_gains": True,
            "action_lag_alpha": [env_cfg.action_lag_alpha_min, env_cfg.action_lag_alpha_max],
            "observation_noise_std": env_cfg.observation_noise_std,
            "observation_bias_std": env_cfg.observation_bias_std,
            "friction": [env_cfg.friction_min, env_cfg.friction_max],
            "obstacle_count_curriculum": [env_cfg.min_obstacles, env_cfg.max_obstacles],
            "obstacle_dimensions_m": list(env_cfg.obstacle_sizes_xy),
        },
    }
    (log_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "reports" / "latest_amr4wd_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    try:
        scalar_series = read_tensorboard_scalars(log_dir)
        evidence = build_training_evidence_report(
            scalar_series=scalar_series,
            checkpoint_roots=[log_dir],
            seed=args.seed,
            num_envs=args.num_envs,
            steps_per_env_per_iteration=agent_cfg.num_steps_per_env,
            requested_iterations=agent_cfg.max_iterations,
            action_contract_version=ACTION_CONTRACT_VERSION,
        )
        write_training_evidence_report(evidence, log_dir / "training_evidence.json")
        write_training_evidence_report(evidence, ROOT / "reports" / "latest_training_evidence.json")
        summary["training_evidence"] = str(log_dir / "training_evidence.json")
        summary["missing_required_metrics"] = evidence["missing_required_metrics"]
        summary["missing_required_checkpoint_types"] = evidence["checkpoints"][
            "missing_required_types"
        ]
    except Exception as error:  # Preserve trained checkpoint if evidence tooling fails.
        summary["training_evidence_error"] = f"{type(error).__name__}: {error}"
    (log_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "reports" / "latest_amr4wd_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    environment.close()
    trace("main-complete")


if __name__ == "__main__":
    try:
        TRACE_PATH.write_text("module-start\n", encoding="utf-8")
        main()
    except BaseException:
        (ROOT / "reports" / "isaac_lab_training_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
