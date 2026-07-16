"""Project configuration for the RL goal-reaching robot.

All settings live here as frozen dataclasses so every module shares one source
of truth. Beginner-friendly: each field has a comment with units and meaning.

RobotParams is re-imported from kinematics (do not redefine it here).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .kinematics import RobotParams


@dataclass(frozen=True)
class EnvConfig:
    """Gymnasium environment settings.

    Attributes:
        arena_width: arena width in meters (x spans 0..arena_width).
        arena_height: arena height in meters (y spans 0..arena_height).
        max_steps: episode step limit; reaching it triggers truncation.
        goal_reach_threshold: distance in meters under which goal is "reached".
        seed: base seed for deterministic reset.
        render_mode: None or "matplotlib" to enable trajectory rendering.
        start_goal_min_distance: minimum meters between start and goal on reset.
    """

    arena_width: float = 5.0
    arena_height: float = 5.0
    max_steps: int = 200
    goal_reach_threshold: float = 0.1
    seed: int = 0
    render_mode: str | None = None
    start_goal_min_distance: float = 1.0

    def __post_init__(self) -> None:
        if self.arena_width <= 0 or self.arena_height <= 0:
            raise ValueError("arena dimensions must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.goal_reach_threshold <= 0:
            raise ValueError("goal_reach_threshold must be positive")
        if self.start_goal_min_distance < 0:
            raise ValueError("start_goal_min_distance must be non-negative")
        if self.render_mode is not None and self.render_mode != "matplotlib":
            raise ValueError(f"unsupported render_mode: {self.render_mode}")


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights. Signs matter: penalties are negative, bonuses positive.

    Attributes:
        progress_gain: multiplier on (prev_distance - new_distance); positive when closer.
        goal_bonus: reward for reaching the goal.
        step_penalty: small negative reward every step (encourages speed).
        collision_penalty: large negative reward on collision.
        jerk_penalty: optional penalty on action change (smooth control); 0 = disabled.
        action_penalty: optional penalty on action magnitude; 0 = disabled.
    """

    progress_gain: float = 1.0
    goal_bonus: float = 10.0
    step_penalty: float = -0.01
    collision_penalty: float = -5.0
    jerk_penalty: float = 0.0
    action_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.progress_gain < 0:
            raise ValueError("progress_gain must be non-negative")
        if self.goal_bonus <= 0:
            raise ValueError("goal_bonus must be positive")
        if self.step_penalty > 0:
            raise ValueError("step_penalty should be non-positive")
        if self.collision_penalty >= 0:
            raise ValueError("collision_penalty should be negative")
        if self.jerk_penalty < 0 or self.action_penalty < 0:
            raise ValueError("jerk_penalty and action_penalty must be non-negative")


@dataclass(frozen=True)
class TrainingConfig:
    """PPO training settings (Stable-Baselines3).

    Attributes:
        algo: algorithm name, currently "PPO".
        policy: SB3 policy class name; MlpPolicy = simple feed-forward net.
        total_timesteps: total environment steps to train for.
        n_steps: rollout horizon per PPO update (rollout buffer size = n_steps * n_envs).
        batch_size: minibatch size for PPO gradient updates.
        learning_rate: optimizer learning rate.
        gamma: discount factor (0..1).
        seed: seed for reproducible training.
        log_dir: directory for TensorBoard logs (relative to project root).
        model_dir: directory for saved checkpoints and best model.
        eval_freq: evaluate policy every N env steps during training.
        checkpoint_freq: save checkpoint every N env steps.
        n_eval_episodes: episodes per evaluation rollouts.
    """

    algo: str = "PPO"
    policy: str = "MlpPolicy"
    total_timesteps: int = 100_000
    n_steps: int = 2048
    batch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    seed: int = 0
    log_dir: str = "logs"
    model_dir: str = "models"
    eval_freq: int = 10_000
    checkpoint_freq: int = 10_000
    n_eval_episodes: int = 10

    def __post_init__(self) -> None:
        if self.algo != "PPO":
            raise ValueError(f"unsupported algo: {self.algo} (only PPO implemented)")
        if self.total_timesteps <= 0 or self.n_steps <= 0 or self.batch_size <= 0:
            raise ValueError("timesteps, n_steps, batch_size must be positive")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if self.n_eval_episodes <= 0:
            raise ValueError("n_eval_episodes must be positive")


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Domain randomization toggles and magnitudes. All disabled by default.

    Enable flags gate each perturbation in environment.py. Magnitudes define the
    range of random variation applied per episode or per step.

    Attributes:
        enable_sensor_noise: add Gaussian noise to observations.
        sensor_noise_std: standard deviation of observation noise.
        enable_action_delay: buffer actions so the robot lags by N steps.
        action_delay_steps: number of steps to delay the commanded action.
        enable_motor_mismatch: per-wheel gain differs from nominal.
        motor_gain_range: max fractional gain mismatch (e.g. 0.1 = +/-10%).
        enable_wheel_slip: reduce effective velocity by a slip factor.
        wheel_slip_range: max fractional slip (e.g. 0.1 = +/-10%).
        enable_friction_variation: vary ground friction (used by PyBullet later).
        friction_range: max fractional friction variation.
    """

    enable_sensor_noise: bool = False
    sensor_noise_std: float = 0.01
    enable_action_delay: bool = False
    action_delay_steps: int = 1
    enable_motor_mismatch: bool = False
    motor_gain_range: float = 0.1
    enable_wheel_slip: bool = False
    wheel_slip_range: float = 0.1
    enable_friction_variation: bool = False
    friction_range: float = 0.1

    def __post_init__(self) -> None:
        if self.sensor_noise_std < 0:
            raise ValueError("sensor_noise_std must be non-negative")
        if self.action_delay_steps < 0:
            raise ValueError("action_delay_steps must be non-negative")
        for name in ("motor_gain_range", "wheel_slip_range", "friction_range"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True)
class PyBulletConfig:
    """PyBullet simulator settings. URDF path is a placeholder (file not created yet).

    Attributes:
        urdf_path: path to robot URDF (placeholder; create the file later).
        time_step: physics step in seconds.
        gravity: vertical acceleration in m/s^2 (negative = downward).
    """

    urdf_path: str = "assets/robot.urdf"
    time_step: float = 0.05
    gravity: float = -9.81

    def __post_init__(self) -> None:
        if self.time_step <= 0:
            raise ValueError("time_step must be positive")


@dataclass(frozen=True)
class ProjectConfig:
    """Aggregate of all sub-configs. One object to pass around the project.

    Attributes:
        robot: physical + control limits (from kinematics.RobotParams).
        env: Gymnasium environment settings.
        reward: reward weights.
        training: PPO training settings.
        domain_randomization: sim-to-real perturbation toggles.
        pybullet: PyBullet simulator settings.
    """

    robot: RobotParams = field(default_factory=RobotParams)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )
    pybullet: PyBulletConfig = field(default_factory=PyBulletConfig)

    def ensure_dirs(self) -> tuple[Path, Path]:
        """Create log_dir and model_dir if missing. Returns (log_path, model_path).

        Call this before training so TensorBoard and checkpoints have a home.
        """
        log_path = Path(self.training.log_dir)
        model_path = Path(self.training.model_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        model_path.mkdir(parents=True, exist_ok=True)
        return log_path, model_path