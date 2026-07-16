"""Isaac Lab goal-reaching task definition (scaffold).

Defines a thin task descriptor and a factory function that, on a machine with
Isaac Lab installed, builds an Isaac Lab environment manager for the goal-reaching
task. Isaac Lab is imported lazily inside build_environment() so this module
imports anywhere (it is a scaffold for inspection on the local laptop).

The observation and action contracts are identical to the local Gymnasium env:
    observation: shape (5,), normalized [dist, rel_bearing, heading_err, v, omega]
    action:      shape (2,), [linear_velocity, angular_velocity]

Observation is built with the shared src.observations.build_observation so a
policy trained locally can be fine-tuned or evaluated in Isaac Lab with the same
input scaling.

Safety stays OUTSIDE the policy: src.safety.safe_command clips the action before
it is converted to wheel commands. (On real Isaac Lab robots this is enforced in
the action processing step; here we keep the same convention.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..observations import ObservationContext, build_observation
from .config import IsaacProjectConfig


@dataclass(frozen=True)
class TaskDescriptor:
    """Human-readable description of the Isaac Lab goal-reaching task.

    Used by train_isaac / evaluate_isaac to register the task and by README/docs
    to explain what the task does. Pure data; no Isaac Lab dependency.
    """

    name: str = "GoalReaching"
    observation_dim: int = 5
    action_dim: int = 2
    description: str = (
        "Differential-drive robot reaches a 2D goal in a walled arena. "
        "Observation is the shared 5-vector; action is [v, omega]. "
        "Terminated on goal reach or wall collision; truncated at max_steps."
    )


def _require_isaac_lab() -> Any:
    """Lazy-import the Isaac Lab environment API with a clear error.

    Isaac Lab is not pip-installable and runs only on a remote GPU box with
    NVIDIA Omniverse Isaac Sim. Raises ImportError with setup pointers when run
    on a machine without it.
    """
    try:
        # Isaac Lab's environment manager lives under omni.isaac.lab (names vary
        # by Isaac Sim version). We import the common entry points lazily.
        from omni.isaac.lab.app import AppLauncher  # type: ignore

        return AppLauncher
    except ImportError as exc:  # pragma: no cover - remote-only
        raise ImportError(
            "Isaac Lab is not available. Install Isaac Sim + Isaac Lab on a "
            "remote GPU machine (see GUIDE.md and src/isaac_lab/README.md). "
            "This scaffold must not run on the local laptop."
        ) from exc


def build_observation_context(config: IsaacProjectConfig) -> ObservationContext:
    """Build the shared ObservationContext from an IsaacProjectConfig."""
    return ObservationContext(
        arena_width=config.scene.arena_width,
        arena_height=config.scene.arena_height,
        v_max=config.robot.v_max,
        omega_max=config.robot.omega_max,
    )


def build_observation_from_state(
    state: np.ndarray, goal: np.ndarray, v: float, omega: float,
    context: ObservationContext,
) -> np.ndarray:
    """Build the normalized observation using the shared builder.

    Thin wrapper so Isaac Lab task code calls the SAME function as the local
    envs, guaranteeing observation parity for policy transfer.
    """
    return build_observation(state, goal, v, omega, context)


def build_environment(config: IsaacProjectConfig, headless: bool = True) -> Any:
    """Build the Isaac Lab environment manager for the goal-reaching task.

    SCAFFOLD: the real Isaac Lab environment registration depends on the Isaac
    Sim version installed on the remote box. This function launches the Isaac
    app (headless by default) and returns the environment manager; the concrete
    task class (a subclass of Isaac Lab's DirectMARLEnv / ManagerBasedRLEnv) is
    filled in on the remote machine. Run ONLY where Isaac Lab is installed.
    """
    AppLauncher = _require_isaac_lab()
    app_launcher = AppLauncher(headless=headless)
    # The version-specific env manager is imported AFTER the app launches.
    from omni.isaac.lab.tasks import (  # type: ignore  # noqa: E402
        ManagedRLEnv,
    )

    # NOTE: register the GoalReaching task with Isaac Lab here on the remote box.
    # The task uses build_observation_from_state + src.safety.safe_command so it
    # matches the local Gymnasium/PyBullet contracts exactly. Left as a scaffold
    # because the exact registration API differs across Isaac Sim versions.
    env = ManagedRLEnv(
        cfg=_env_cfg_stub(config),
    )
    app_launcher.app.close() if False else None  # app lifecycle handled by caller
    return env


def _env_cfg_stub(config: IsaacProjectConfig) -> dict[str, Any]:
    """Return a minimal, human-readable cfg dict describing the env.

    Real Isaac Lab uses a structured dataclass cfg; this stub documents the
    fields the task needs (scene, robot, obs/action dims, rewards) so the remote
    implementation is straightforward. Not executed on the local laptop.
    """
    return {
        "scene": {"num_envs": config.scene.num_envs, "env_spacing": 6.0},
        "robot": {"usd_path": config.scene.robot_usd_path},
        "observations": {"dim": TaskDescriptor().observation_dim},
        "actions": {
            "dim": TaskDescriptor().action_dim,
            "v_max": config.robot.v_max,
            "omega_max": config.robot.omega_max,
        },
        "rewards": {
            "progress_gain": config.task.progress_gain,
            "success_reward": config.task.success_reward,
            "step_penalty": config.task.step_penalty,
            "collision_penalty": config.task.collision_penalty,
        },
        "limits": {
            "goal_reach_threshold": config.task.goal_reach_threshold,
            "max_steps": config.task.max_steps,
        },
    }


def task_descriptor() -> TaskDescriptor:
    """Return the TaskDescriptor for documentation and registration helpers."""
    return TaskDescriptor()