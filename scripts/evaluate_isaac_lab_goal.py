"""Evaluate AMR4WD PPO on repeatable Isaac Lab acceptance scenarios."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as metadata
import json
import math
import sys
import time
import traceback
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ERROR_REPORT = ROOT / "reports" / "amr4wd_evaluation_error.txt"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Absolute path to model_final.pt")
parser.add_argument(
    "--episodes",
    type=int,
    default=20,
    help="Number of named plus deterministic-random acceptance scenarios",
)
parser.add_argument(
    "--nominal_episodes",
    type=int,
    default=100,
    help="Additional unseen empty-world episodes used for 90%% nominal success gate",
)
parser.add_argument("--seed_base", type=int, default=91_000)
parser.add_argument("--max_retries_per_test", type=int, default=3)
parser.add_argument(
    "--min_nominal_success_rate",
    type=float,
    default=0.90,
    help="Minimum first-attempt success rate on unseen nominal empty-world episodes",
)
parser.add_argument("--output", default="reports/amr4wd_20_unseen_episodes.json")
parser.add_argument("--artifacts_dir", default="artifacts/evaluation")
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
)
from src.isaac_lab.evaluation_reporting import (  # noqa: E402
    AttemptRecord,
    should_retry,
    write_evaluation_artifacts,
)
from src.isaac_lab.evaluation_scenarios import (  # noqa: E402
    EvaluationScenario,
    random_unseen_scenario,
    required_acceptance_scenarios,
)
from src.isaac_lab.reference_planner import plan_reference_path  # noqa: E402
from src.isaac_lab.rsl_rl_goal_cfg import AMR4WDPPORunnerCfg  # noqa: E402


FINAL_COLUMNS = (
    "Scenario",
    "Seed",
    "Attempts",
    "Retries",
    "Result",
    "Failure Reason",
    "Time to Goal",
    "Final Distance",
)


def _distance(a: list[float], b: list[float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _path_length(points: list[list[float]]) -> float:
    return sum(_distance(a, b) for a, b in zip(points, points[1:]))


def _all_tensor_leaves_finite(value: object) -> bool:
    """Validate tensors inside TensorDict/dict observations recursively."""
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all().item())
    if isinstance(value, Mapping) or hasattr(value, "items"):
        return all(_all_tensor_leaves_finite(item) for _, item in value.items())
    raise TypeError(f"Unsupported observation leaf/container: {type(value).__name__}")


def _build_scenarios(
    count: int, seed_base: int, nominal_episodes: int
) -> list[EvaluationScenario]:
    """Return required tests, obstacle layouts, then separate nominal cohort."""
    required_count = len(required_acceptance_scenarios(seed_base))
    if count < required_count:
        raise ValueError(f"--episodes must be at least {required_count} to include required scenarios")
    if nominal_episodes < 1:
        raise ValueError("--nominal_episodes must be positive")
    scenarios = required_acceptance_scenarios(seed_base)
    next_seed = seed_base + len(scenarios)
    while len(scenarios) < count:
        scenarios.append(
            random_unseen_scenario(next_seed, include_obstacles=True, category="obstacle")
        )
        next_seed += 1
    for index in range(nominal_episodes):
        scenarios.append(
            random_unseen_scenario(
                next_seed + index,
                name=f"nominal_empty_world_{index + 1:03d}",
                include_obstacles=False,
                category="nominal",
            )
        )
    return scenarios


def _failure_reason(
    *,
    success: bool,
    collision: bool,
    boundary: bool,
    timeout: bool,
    invalid_state: bool,
    initial_distance: float,
    final_distance: float,
) -> str:
    """Return one stable diagnostic label; never hide persistent failures."""
    if success:
        return ""
    if invalid_state or not math.isfinite(final_distance):
        return "invalid_state"
    if collision:
        return "collision"
    if boundary:
        return "boundary_exit"
    if timeout and final_distance >= initial_distance - 0.10:
        return "insufficient_progress"
    if timeout:
        return "timeout"
    return "unknown_terminal"


def _write_exact_scenario_csv(summary: dict[str, object], output_dir: Path) -> None:
    """Keep acceptance CSV schema exact even when JSON retains richer metrics."""
    rows = summary["scenarios"]
    with (output_dir / "scenario_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(FINAL_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)  # type: ignore[arg-type]


def _scenario_payload(
    scenario: EvaluationScenario, base_env: AMR4WDNavigationEnv
) -> dict[str, Any]:
    """Adapt immutable test definition to environment's complete reset contract."""
    return {
        "start_xy": list(scenario.start_xy),
        "start_yaw": scenario.start_yaw_rad,
        "goal_xy": list(scenario.goal_xy),
        "obstacle_centers": [list(center) for center in scenario.obstacle_centers_xy],
        "obstacle_active": list(scenario.obstacle_active),
        # Spawned cuboid geometry is fixed; retries preserve exact runtime sizes.
        "obstacle_sizes": base_env._obstacle_sizes[0].detach().cpu().tolist(),
        "motor_strength": list(scenario.motor_strength),
        "action_lag_alpha": scenario.action_lag_alpha,
        "observation_bias": list(scenario.observation_bias),
        "friction": scenario.friction,
    }


def main() -> None:
    """Run deterministic policy on exact scenarios with bounded same-case retries."""
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    policy_contract = validate_checkpoint_policy_contract(checkpoint)
    if args.max_retries_per_test < 0:
        raise ValueError("--max_retries_per_test cannot be negative")
    if not 0.0 <= args.min_nominal_success_rate <= 1.0:
        raise ValueError("--min_nominal_success_rate must be in [0, 1]")
    scenarios = _build_scenarios(args.episodes, args.seed_base, args.nominal_episodes)

    env_cfg = AMR4WDNavigationEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed_base
    env_cfg.randomize_full_obstacle_range = False
    agent_cfg = AMR4WDPPORunnerCfg()
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    base_env = AMR4WDNavigationEnv(cfg=env_cfg)
    if not hasattr(base_env, "set_next_reset_scenario"):
        raise RuntimeError(
            "AMR4WDNavigationEnv lacks set_next_reset_scenario; exact retry contract unavailable"
        )
    environment = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=base_env.device)

    attempts: list[AttemptRecord] = []
    detailed_attempts: list[dict[str, object]] = []
    try:
        for scenario in scenarios:
            scenario_records: list[AttemptRecord] = []
            while True:
                attempt_number = len(scenario_records) + 1
                # Same seed and full scenario payload intentionally repeat identical case.
                torch.manual_seed(scenario.seed)
                scenario_dict = _scenario_payload(scenario, base_env)
                base_env.set_next_reset_scenario(0, scenario_dict)
                base_env.reset()
                observations = environment.get_observations()
                origin = base_env.scene.env_origins[0, :2]
                start = (base_env.robot.data.root_pos_w[0, :2] - origin).detach().cpu().tolist()
                goal = base_env._goal_positions[0].detach().cpu().tolist()
                active = base_env._obstacle_active[0].detach().cpu()
                obstacle_centers = base_env._obstacle_centers[0][active].detach().cpu().tolist()
                obstacle_sizes = base_env._obstacle_sizes[0][active].detach().cpu().tolist()
                trajectory: list[list[float]] = [start]
                reward_total = 0.0
                invalid_state = False
                started = time.perf_counter()
                step = -1

                for step in range(base_env.max_episode_length):
                    with torch.no_grad():
                        actions = policy(observations)
                    if not bool(torch.isfinite(actions).all()) or not _all_tensor_leaves_finite(observations):
                        invalid_state = True
                        break
                    observations, rewards, dones, _ = environment.step(actions)
                    if not bool(torch.isfinite(rewards).all()) or not _all_tensor_leaves_finite(observations):
                        invalid_state = True
                        break
                    reward_total += float(rewards[0].item())
                    if bool(dones[0].item()):
                        terminal = base_env.completed_terminal_position[0].detach().cpu().tolist()
                        trajectory.append(terminal)
                        break
                    position = (base_env.robot.data.root_pos_w[0, :2] - origin).detach().cpu().tolist()
                    trajectory.append(position)

                elapsed = time.perf_counter() - started
                if hasattr(base_env, "completed_invalid_state"):
                    invalid_state = invalid_state or bool(
                        base_env.completed_invalid_state[0].item()
                    )
                success = False if invalid_state else bool(base_env.completed_success[0].item())
                collision = False if invalid_state else bool(base_env.completed_collision[0].item())
                timeout = False if invalid_state else bool(base_env.completed_timeout[0].item())
                boundary = False if invalid_state else bool(base_env.completed_boundary_failure[0].item())
                if invalid_state:
                    terminal = (base_env.robot.data.root_pos_w[0, :2] - origin).detach().cpu().tolist()
                    if trajectory[-1] != terminal:
                        trajectory.append(terminal)
                    final_distance = _distance(terminal, goal)
                else:
                    final_distance = float(base_env.completed_terminal_distance[0].item())
                initial_distance = _distance(start, goal)
                steps = step + 1
                duration = steps * base_env.step_dt
                reason = _failure_reason(
                    success=success,
                    collision=collision,
                    boundary=boundary,
                    timeout=timeout,
                    invalid_state=invalid_state,
                    initial_distance=initial_distance,
                    final_distance=final_distance,
                )
                path_length = _path_length(trajectory)
                planned_path = plan_reference_path(
                    start,
                    goal,
                    scenario_dict["obstacle_centers"],
                    scenario_dict["obstacle_sizes"],
                    scenario_dict["obstacle_active"],
                    arena_half_extent_m=base_env.cfg.arena_half_extent,
                    robot_radius_m=base_env.cfg.robot_collision_radius_m,
                )
                record = AttemptRecord(
                    scenario=scenario.name,
                    seed=scenario.seed,
                    category=scenario.category,
                    attempt=attempt_number,
                    retry=attempt_number - 1,
                    passed=success,
                    failure_reason=reason,
                    time_to_goal_s=duration if success else None,
                    final_distance_m=final_distance,
                    reward=reward_total,
                    steps=steps,
                    path_length_m=path_length,
                    path_efficiency=(
                        min(
                            1.0,
                            max(0.0, (initial_distance - final_distance) / path_length),
                        )
                        if path_length > 1.0e-6
                        else 0.0
                    ),
                    episode_duration_s=duration,
                )
                attempts.append(record)
                scenario_records.append(record)
                detailed_attempts.append(
                    {
                        **asdict(record),
                        "wall_clock_s": elapsed,
                        "start_m": start,
                        "goal_m": goal,
                        "straight_line_reference_m": [start, goal],
                        "planned_trajectory_m": planned_path,
                        "planned_path_found": bool(planned_path),
                        "reference_path_m": planned_path if planned_path else [start, goal],
                        "executed_trajectory_m": trajectory,
                        "collision_point_m": trajectory[-1] if collision else None,
                        "path_efficiency": record.path_efficiency,
                        "scenario_definition": scenario_dict,
                        "obstacles": [
                            {"center_m": center, "size_m": size}
                            for center, size in zip(obstacle_centers, obstacle_sizes, strict=True)
                        ],
                    }
                )
                if not should_retry(scenario_records, args.max_retries_per_test):
                    break

        artifact_dir = ROOT / args.artifacts_dir
        summary = write_evaluation_artifacts(
            attempts,
            str(checkpoint.resolve()),
            args.max_retries_per_test,
            artifact_dir,
            ACTION_CONTRACT_VERSION,
        )
        _write_exact_scenario_csv(summary, artifact_dir)
        report = {
            "task": "AMR4WD named acceptance and unseen-layout evaluation",
            "robot": "amr4wd_research_platform",
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "checkpoint_policy_contract": policy_contract,
            "checkpoint": str(checkpoint.resolve()),
            "deterministic_policy": True,
            "same_scenario_retry": True,
            "max_retries_per_test": args.max_retries_per_test,
            "held_out_seed_base": args.seed_base,
            "scenario_definitions": [asdict(scenario) for scenario in scenarios],
            "attempts": detailed_attempts,
            "summary": summary,
        }
        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        nominal_rate = summary["nominal_first_attempt_success_rate"]
        if nominal_rate is None or float(nominal_rate) < args.min_nominal_success_rate:
            raise RuntimeError(
                "Checkpoint rejected: nominal empty-world first-attempt success "
                f"{nominal_rate!r} is below required {args.min_nominal_success_rate:.1%}. "
                f"Measured artifacts retained at {artifact_dir}."
            )
    finally:
        environment.close()


if __name__ == "__main__":
    ERROR_REPORT.unlink(missing_ok=True)
    try:
        main()
    except BaseException:
        ERROR_REPORT.parent.mkdir(parents=True, exist_ok=True)
        ERROR_REPORT.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close(wait_for_replicator=False)
