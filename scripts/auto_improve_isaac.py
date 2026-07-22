r"""Run bounded PPO improvement cycles, validate candidates, then open Isaac viewer.

This is intentionally not one-episode online learning. Navigation failures become
experience during a new PPO training batch. Every candidate is evaluated against
the current best checkpoint on identical held-out seeds and is promoted only when
the lexicographic validation score improves. Process crashes are logged and
retried; corrupt physics is never treated as useful training experience.

Run with Isaac's bundled Python, not inside an Isaac Kit process::

    D:\IsaacLab\_isaac_sim\python.bat scripts\auto_improve_isaac.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
ISAAC_LAB = Path(r"D:\IsaacLab\isaaclab.bat")
BEST_CHECKPOINT = ROOT / "models" / "isaac_lab" / "best_model.pt"
POLICY_CONTRACT = ROOT / "models" / "isaac_lab" / "policy_contract.json"
AUTO_ROOT = ROOT / "artifacts" / "auto_improve"
STATE_PATH = AUTO_ROOT / "state.json"
LOCK_PATH = AUTO_ROOT / "running.lock"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _checkpoint_iteration(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "iter" not in payload:
        raise ValueError(f"checkpoint lacks RSL-RL iteration: {checkpoint}")
    return int(payload["iter"])


def _command_text(parts: list[str]) -> str:
    return subprocess.list2cmdline(parts)


def _run_process(
    command: list[str],
    log_path: Path,
    *,
    retries: int,
    retry_delay_s: float,
) -> dict[str, Any]:
    """Run a child command, logging all output and retrying bounded failures."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[{_utc_now()}] attempt={attempt} command={_command_text(command)}\n")
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        record = {
            "attempt": attempt,
            "return_code": completed.returncode,
            "elapsed_seconds": time.perf_counter() - started,
        }
        attempts.append(record)
        if completed.returncode == 0:
            return {"passed": True, "attempts": attempts, "log": str(log_path)}
        if attempt <= retries:
            time.sleep(retry_delay_s)
    raise RuntimeError(
        f"command failed after {len(attempts)} attempts; log={log_path}; "
        f"last_return_code={attempts[-1]['return_code']}"
    )


def _isaac_command(script: str, *arguments: str) -> list[str]:
    if not ISAAC_LAB.is_file():
        raise FileNotFoundError(f"Isaac Lab launcher missing: {ISAAC_LAB}")
    return ["cmd.exe", "/d", "/s", "/c", str(ISAAC_LAB), "-p", script, *arguments]


def _evaluation_score(summary: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Higher score wins; first-attempt validation dominates secondary metrics."""
    return (
        float(summary["nominal_first_attempt_success_rate"]),
        float(summary["first_attempt_success_rate"]),
        -float(summary["collision_rate"]),
        -float(summary["average_final_distance_m"]),
        -float(summary["average_time_to_goal_s"]),
    )


def _promote_candidate(candidate: Path, cycle_dir: Path) -> dict[str, Any]:
    """Archive old best and promote checkpoint plus mandatory contract sidecar."""
    source_sidecar = candidate.parent / "policy_contract.json"
    if not source_sidecar.is_file():
        raise FileNotFoundError(f"candidate policy contract missing: {source_sidecar}")
    archive = cycle_dir / "previous_best"
    archive.mkdir(parents=True, exist_ok=True)
    if BEST_CHECKPOINT.is_file():
        shutil.copy2(BEST_CHECKPOINT, archive / "best_model.pt")
    if POLICY_CONTRACT.is_file():
        shutil.copy2(POLICY_CONTRACT, archive / "policy_contract.json")
    BEST_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, BEST_CHECKPOINT)
    shutil.copy2(source_sidecar, POLICY_CONTRACT)
    return {
        "candidate": str(candidate),
        "promoted_to": str(BEST_CHECKPOINT),
        "checkpoint_sha256": _sha256(BEST_CHECKPOINT),
        "previous_best_archive": str(archive),
    }


def _latest_training_checkpoint() -> Path:
    report = _load_json(ROOT / "reports" / "latest_amr4wd_training.json")
    checkpoint = Path(str(report["final_checkpoint"]))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"training report checkpoint missing: {checkpoint}")
    return checkpoint


def _evaluate(
    checkpoint: Path,
    output_dir: Path,
    *,
    seed_base: int,
    stress_episodes: int,
    nominal_episodes: int,
    process_retries: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = output_dir / "detailed_episodes.json"
    command = _isaac_command(
        "scripts\\evaluate_isaac_lab_goal.py",
        "--headless",
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        str(stress_episodes),
        "--nominal_episodes",
        str(nominal_episodes),
        "--seed_base",
        str(seed_base),
        "--max_retries_per_test",
        "0",
        "--min_nominal_success_rate",
        "0.0",
        "--artifacts_dir",
        str(output_dir),
        "--output",
        str(output),
    )
    process = _run_process(
        command,
        output_dir / "evaluation.log",
        retries=process_retries,
        retry_delay_s=10.0,
    )
    return _load_json(output)["summary"], process


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--iterations_per_cycle", type=int, default=100)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--training_seed", type=int, default=20260718)
    parser.add_argument("--evaluation_seed", type=int, default=120000)
    parser.add_argument("--stress_episodes", type=int, default=8)
    parser.add_argument("--nominal_episodes", type=int, default=20)
    parser.add_argument("--minimum_nominal_success", type=float, default=0.90)
    parser.add_argument("--process_retries", type=int, default=1)
    parser.add_argument("--viewer_seed", type=int, default=130000)
    parser.add_argument(
        "--viewer_obstacle_mode", choices=("none", "random", "maximum"), default="random"
    )
    parser.add_argument("--viewer_hold_seconds", type=float, default=3600.0)
    parser.add_argument("--no_viewer", action="store_true")
    args = parser.parse_args()

    if args.cycles < 1 or args.iterations_per_cycle < 1:
        raise ValueError("cycles and iterations_per_cycle must be positive")
    if args.num_envs < 1 or args.stress_episodes < 1 or args.nominal_episodes < 1:
        raise ValueError("environment and evaluation counts must be positive")
    if not 0.0 <= args.minimum_nominal_success <= 1.0:
        raise ValueError("minimum_nominal_success must be in [0, 1]")
    if args.process_retries < 0:
        raise ValueError("process_retries cannot be negative")
    if LOCK_PATH.exists():
        raise RuntimeError(f"auto-improvement lock already exists: {LOCK_PATH}")
    if not BEST_CHECKPOINT.is_file() or not POLICY_CONTRACT.is_file():
        raise FileNotFoundError("best checkpoint and policy contract are required")

    AUTO_ROOT.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(
        json.dumps({"pid": __import__("os").getpid(), "started_at_utc": _utc_now()}),
        encoding="utf-8",
    )
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "started_at_utc": _utc_now(),
        "cycles_requested": args.cycles,
        "cycles": [],
        "best_checkpoint": str(BEST_CHECKPOINT),
        "initial_best_sha256": _sha256(BEST_CHECKPOINT),
    }
    _write_json(STATE_PATH, state)

    try:
        for cycle in range(1, args.cycles + 1):
            cycle_dir = AUTO_ROOT / f"cycle_{cycle:03d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            current_iteration = _checkpoint_iteration(BEST_CHECKPOINT)
            target_iterations = current_iteration + 1 + args.iterations_per_cycle
            cycle_state: dict[str, Any] = {
                "cycle": cycle,
                "started_at_utc": _utc_now(),
                "source_checkpoint": str(BEST_CHECKPOINT),
                "source_checkpoint_sha256": _sha256(BEST_CHECKPOINT),
                "source_iteration": current_iteration,
                "target_iterations": target_iterations,
                "navigation_failure_handling": "PPO training batch; no evaluation-time weight updates",
            }
            state["cycles"].append(cycle_state)
            _write_json(STATE_PATH, state)

            training_command = _isaac_command(
                "scripts\\train_isaac_lab_goal.py",
                "--headless",
                "--num_envs",
                str(args.num_envs),
                "--max_iterations",
                str(target_iterations),
                "--seed",
                str(args.training_seed + cycle - 1),
                "--resume_checkpoint",
                str(BEST_CHECKPOINT),
            )
            cycle_state["training_process"] = _run_process(
                training_command,
                cycle_dir / "training.log",
                retries=args.process_retries,
                retry_delay_s=15.0,
            )
            candidate = _latest_training_checkpoint()
            cycle_state["candidate_checkpoint"] = str(candidate)
            cycle_state["candidate_checkpoint_sha256"] = _sha256(candidate)

            shared_seed = args.evaluation_seed + (cycle - 1) * 1000
            baseline_summary, baseline_process = _evaluate(
                BEST_CHECKPOINT,
                cycle_dir / "baseline",
                seed_base=shared_seed,
                stress_episodes=args.stress_episodes,
                nominal_episodes=args.nominal_episodes,
                process_retries=args.process_retries,
            )
            candidate_summary, candidate_process = _evaluate(
                candidate,
                cycle_dir / "candidate",
                seed_base=shared_seed,
                stress_episodes=args.stress_episodes,
                nominal_episodes=args.nominal_episodes,
                process_retries=args.process_retries,
            )
            baseline_score = _evaluation_score(baseline_summary)
            candidate_score = _evaluation_score(candidate_summary)
            promote = (
                float(candidate_summary["nominal_first_attempt_success_rate"])
                >= args.minimum_nominal_success
                and candidate_score > baseline_score
            )
            cycle_state.update(
                {
                    "evaluation_seed": shared_seed,
                    "baseline_process": baseline_process,
                    "candidate_process": candidate_process,
                    "baseline_summary": baseline_summary,
                    "candidate_summary": candidate_summary,
                    "baseline_score": list(baseline_score),
                    "candidate_score": list(candidate_score),
                    "promoted": promote,
                }
            )
            if promote:
                cycle_state["promotion"] = _promote_candidate(candidate, cycle_dir)
            else:
                cycle_state["promotion_reason"] = (
                    "candidate did not beat current best on identical held-out seeds"
                )
            cycle_state["completed_at_utc"] = _utc_now()
            _write_json(cycle_dir / "cycle_summary.json", cycle_state)
            _write_json(STATE_PATH, state)

        state["status"] = "training_and_evaluation_complete"
        state["final_best_sha256"] = _sha256(BEST_CHECKPOINT)
        state["completed_at_utc"] = _utc_now()
        _write_json(STATE_PATH, state)

        if not args.no_viewer:
            viewer_command = _isaac_command(
                "scripts\\view_isaac_lab_goal.py",
                "--checkpoint",
                str(BEST_CHECKPOINT),
                "--episode_seed",
                str(args.viewer_seed),
                "--obstacle_mode",
                args.viewer_obstacle_mode,
                "--real_time",
                "--hold_seconds",
                str(args.viewer_hold_seconds),
            )
            state["status"] = "viewer_running"
            state["viewer_command"] = viewer_command
            _write_json(STATE_PATH, state)
            _run_process(
                viewer_command,
                AUTO_ROOT / "viewer.log",
                retries=args.process_retries,
                retry_delay_s=10.0,
            )
            state["status"] = "complete"
            state["viewer_completed_at_utc"] = _utc_now()
            _write_json(STATE_PATH, state)
    except BaseException as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        state["failed_at_utc"] = _utc_now()
        _write_json(STATE_PATH, state)
        raise
    finally:
        LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
