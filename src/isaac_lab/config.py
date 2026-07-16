"""Configuration for the Isaac Lab goal-reaching task.

Mirrors the relevant fields of src.config so the same task is expressed in both
the local (Gymnasium / PyBullet) and remote (Isaac Lab) stacks. Isaac Lab-specific
fields (scene, robot asset, physics) are kept minimal and beginner-friendly.

No Isaac Lab import here: this module is pure data, so it imports anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..kinematics import RobotParams


@dataclass(frozen=True)
class IsaacSceneConfig:
    """Isaac Lab scene / asset settings.

    Attributes:
        robot_usd_path: path or identifier of the robot USD asset in Isaac Lab assets.
        arena_width: arena width in meters (x spans 0..arena_width).
        arena_height: arena height in meters (y spans 0..arena_height).
        num_envs: number of parallel environments simulated on the GPU.
        gravity: vertical acceleration in m/s^2 (negative = downward).
        sim_step: physics step in seconds (Isaac Lab sim dt).
        control_decimation: sim steps per control action (control_dt = sim_step * this).
    """

    robot_usd_path: str = "isaac_assets/diff_drive_robot.usd"
    arena_width: float = 5.0
    arena_height: float = 5.0
    num_envs: int = 64
    gravity: float = -9.81
    sim_step: float = 0.0167  # ~60 Hz physics
    control_decimation: int = 3  # control_dt ~ 0.05 s to match local env

    def __post_init__(self) -> None:
        if self.arena_width <= 0 or self.arena_height <= 0:
            raise ValueError("arena dimensions must be positive")
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if self.sim_step <= 0:
            raise ValueError("sim_step must be positive")
        if self.control_decimation < 1:
            raise ValueError("control_decimation must be >= 1")

    @property
    def control_dt(self) -> float:
        """Control timestep in seconds = sim_step * control_decimation."""
        return self.sim_step * self.control_decimation


@dataclass(frozen=True)
class IsaacTaskConfig:
    """Goal-reaching task settings shared with the local environments.

    Attributes:
        goal_reach_threshold: distance in meters under which the goal is reached.
        max_steps: episode step limit (truncation).
        start_goal_min_distance: minimum meters between start and goal on reset.
        success_reward: bonus for reaching the goal.
        step_penalty: small per-step penalty.
        collision_penalty: penalty for hitting a wall.
        progress_gain: multiplier on (prev_distance - new_distance).
    """

    goal_reach_threshold: float = 0.1
    max_steps: int = 200
    start_goal_min_distance: float = 1.0
    success_reward: float = 10.0
    step_penalty: float = -0.01
    collision_penalty: float = -5.0
    progress_gain: float = 1.0

    def __post_init__(self) -> None:
        if self.goal_reach_threshold <= 0:
            raise ValueError("goal_reach_threshold must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")


@dataclass(frozen=True)
class IsaacTrainingConfig:
    """PPO training settings for the Isaac Lab task (RSL-RL / SKRL compatible).

    Kept parallel to src.config.TrainingConfig so results are comparable.

    Attributes:
        total_timesteps: total env steps to train for (across all parallel envs).
        n_steps: rollout horizon per env.
        batch_size: minibatch size.
        learning_rate: optimizer learning rate.
        gamma: discount factor.
        seed: reproducibility seed.
        experiment_name: name used for the Isaac Lab output directory / logs.
        checkpoint_dir: where trained models are written.
    """

    total_timesteps: int = 100_000
    n_steps: int = 2048
    batch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    seed: int = 0
    experiment_name: str = "goal_reaching"
    checkpoint_dir: str = "isaac_models"

    def __post_init__(self) -> None:
        if self.total_timesteps <= 0 or self.n_steps <= 0 or self.batch_size <= 0:
            raise ValueError("total_timesteps, n_steps, batch_size must be positive")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")


@dataclass(frozen=True)
class IsaacProjectConfig:
    """Aggregate Isaac Lab config: scene + task + training + robot params."""

    robot: RobotParams = field(default_factory=RobotParams)
    scene: IsaacSceneConfig = field(default_factory=IsaacSceneConfig)
    task: IsaacTaskConfig = field(default_factory=IsaacTaskConfig)
    training: IsaacTrainingConfig = field(default_factory=IsaacTrainingConfig)