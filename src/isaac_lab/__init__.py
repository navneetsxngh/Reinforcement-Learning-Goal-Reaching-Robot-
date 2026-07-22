"""Gym registration for the AMR4WD Isaac Lab navigation task.

This module deliberately registers string entry points without importing
Isaac Lab. Local CPU-only tooling can therefore inspect the task metadata,
while ``gym.make`` resolves the actual DirectRLEnv classes only after Isaac Sim
has been launched. Isaac Lab 2.3.2 uses this string-entry-point convention for
external tasks.
"""

from __future__ import annotations

import gymnasium as gym


AMR4WD_TASK_ID = "Isaac-AMR4WD-Navigation-Direct-v0"
AMR4WD_ENV_ENTRY_POINT = "src.isaac_lab.direct_goal_env:AMR4WDNavigationEnv"
AMR4WD_ENV_CFG_ENTRY_POINT = "src.isaac_lab.direct_goal_env:AMR4WDNavigationEnvCfg"
AMR4WD_RSL_RL_CFG_ENTRY_POINT = "src.isaac_lab.rsl_rl_goal_cfg:AMR4WDPPORunnerCfg"


def register_amr4wd_task() -> None:
    """Register one canonical task and reject conflicting registrations.

    Importing a Python package more than once should remain harmless. A task
    with this ID but different entry points is unsafe because ``--task`` could
    silently launch unrelated code, so that case fails closed.
    """

    expected_kwargs = {
        "env_cfg_entry_point": AMR4WD_ENV_CFG_ENTRY_POINT,
        "rsl_rl_cfg_entry_point": AMR4WD_RSL_RL_CFG_ENTRY_POINT,
    }
    existing = gym.registry.get(AMR4WD_TASK_ID)
    if existing is not None:
        if existing.entry_point != AMR4WD_ENV_ENTRY_POINT or any(
            existing.kwargs.get(key) != value for key, value in expected_kwargs.items()
        ):
            raise RuntimeError(
                f"Conflicting Gym registration for {AMR4WD_TASK_ID!r}: {existing}"
            )
        return

    gym.register(
        id=AMR4WD_TASK_ID,
        entry_point=AMR4WD_ENV_ENTRY_POINT,
        disable_env_checker=True,
        kwargs=expected_kwargs,
    )


register_amr4wd_task()


__all__ = [
    "AMR4WD_TASK_ID",
    "AMR4WD_ENV_ENTRY_POINT",
    "AMR4WD_ENV_CFG_ENTRY_POINT",
    "AMR4WD_RSL_RL_CFG_ENTRY_POINT",
    "register_amr4wd_task",
]
