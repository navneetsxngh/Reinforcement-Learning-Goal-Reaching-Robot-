"""Custom Gymnasium environment: differential-drive robot reaches a 2D goal.

Observation (normalized, shape (5,)):
    [relative_goal_distance, relative_goal_bearing, heading_error,
     linear_velocity, angular_velocity]

Action (continuous, shape (2,)):
    [linear_velocity, angular_velocity]
    linear  in [-0.5, +0.5] m/s
    angular in [-1.0, +1.0] rad/s

Episode end:
    terminated=True on goal reach OR wall collision (leaving arena box).
    truncated=True on max_steps reached.

Safety: action clipping + emergency stop live in src.safety, OUTSIDE the policy.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import DomainRandomizationConfig, EnvConfig, RewardConfig
from .domain_randomization import (
    ActionDelayBuffer,
    apply_motor_mismatch,
    apply_sensor_noise,
    apply_wheel_slip,
)
from .geometry import distance
from .kinematics import RobotParams, step_pose
from .observations import ObservationContext, build_observation
from .rendering import TrajectoryRenderer
from .rewards import compute_reward
from .safety import EmergencyStop, safe_command


class GoalReachingEnv(gym.Env):
    """Gymnasium environment for differential-drive goal reaching.

    Args:
        env_config: EnvConfig with arena size, step limit, thresholds.
        reward_config: RewardConfig with reward weights.
        dr_config: optional DomainRandomizationConfig (all disabled by default).
        robot_params: optional RobotParams; defaults to kinematics.RobotParams().
    """

    metadata = {"render_modes": ["matplotlib"]}

    def __init__(
        self,
        env_config: EnvConfig | None = None,
        reward_config: RewardConfig | None = None,
        dr_config: DomainRandomizationConfig | None = None,
        robot_params: RobotParams | None = None,
    ) -> None:
        super().__init__()
        self.env_config = env_config or EnvConfig()
        self.reward_config = reward_config or RewardConfig()
        self.dr_config = dr_config or DomainRandomizationConfig()
        self.robot = robot_params or RobotParams()

        # Action space: [linear_velocity, angular_velocity] with spec limits.
        self.action_space = spaces.Box(
            low=np.array([-self.robot.v_max, -self.robot.omega_max], dtype=np.float32),
            high=np.array([self.robot.v_max, self.robot.omega_max], dtype=np.float32),
            dtype=np.float32,
        )
        # Observation space: normalized values, unbounded but typically in [-1, 1]-ish.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        self.estop = EmergencyStop()
        self._obs_context = ObservationContext(
            arena_width=self.env_config.arena_width,
            arena_height=self.env_config.arena_height,
            v_max=self.robot.v_max,
            omega_max=self.robot.omega_max,
        )
        self._rng: np.random.Generator = np.random.default_rng(self.env_config.seed)
        self._state: np.ndarray = np.zeros(3, dtype=np.float64)  # [x, y, theta]
        self._goal: np.ndarray = np.zeros(2, dtype=np.float64)
        self._v: float = 0.0
        self._omega: float = 0.0
        self._step_count: int = 0
        self._prev_action: np.ndarray | None = None
        self._delay_buffer = ActionDelayBuffer(self.dr_config.action_delay_steps)
        self._renderer: TrajectoryRenderer | None = None
        if self.env_config.render_mode == "matplotlib":
            self._renderer = TrajectoryRenderer(
                self.env_config.arena_width, self.env_config.arena_height
            )

    # ----- helpers ---------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build the normalized observation vector via the shared observations module."""
        obs = build_observation(
            state=self._state,
            goal=self._goal,
            linear_velocity=self._v,
            angular_velocity=self._omega,
            context=self._obs_context,
        )
        if self.dr_config.enable_sensor_noise:
            obs = apply_sensor_noise(obs, self.dr_config, self._rng)
        return obs

    def _sample_position(self) -> np.ndarray:
        """Sample a random (x, y) position uniformly inside the arena."""
        x = self._rng.uniform(0.0, self.env_config.arena_width)
        y = self._rng.uniform(0.0, self.env_config.arena_height)
        return np.array([x, y], dtype=np.float64)

    def _is_collision(self) -> bool:
        """True if the robot left the arena box (wall collision)."""
        x, y = self._state[0], self._state[1]
        return (
            x < 0.0 or x > self.env_config.arena_width
            or y < 0.0 or y > self.env_config.arena_height
        )

    # ----- Gymnasium API ---------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the episode: random start + goal, zero velocity, fresh renderer.

        Returns: (observation, info). info holds the start and goal positions.
        """
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed if seed is not None else self.env_config.seed)
        self._step_count = 0
        self._prev_action = None
        self._v = 0.0
        self._omega = 0.0
        self.estop.reset()
        self._delay_buffer = ActionDelayBuffer(self.dr_config.action_delay_steps)

        # Sample start and goal with a minimum separation.
        self._state = np.append(self._sample_position(), self._rng.uniform(-np.pi, np.pi))
        self._goal = self._sample_position()
        attempts = 0
        while distance(self._state[:2], self._goal) < self.env_config.start_goal_min_distance:
            self._goal = self._sample_position()
            attempts += 1
            if attempts > 1000:
                break  # avoid infinite loop in tiny arenas

        if self._renderer is not None:
            self._renderer.reset()
            self._renderer.set_goal(self._goal)
            self._renderer.record(self._state)

        info = {"start": self._state[:2].copy(), "goal": self._goal.copy()}
        return self._get_obs(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one action, advance the simulator, compute reward and termination.

        Returns: (observation, reward, terminated, truncated, info).
        """
        action_arr = np.asarray(action, dtype=np.float64).ravel()
        if action_arr.size != 2:
            raise ValueError(f"action must have 2 elements, got {action_arr.size}")

        # Safety layer first: e-stop override + speed clipping, outside the policy.
        safe = safe_command(action_arr, self.robot.v_max, self.robot.omega_max, self.estop)

        # Domain randomization on the commanded action (motor mismatch, delay).
        if self.dr_config.enable_action_delay:
            safe = self._delay_buffer.get(safe)
        if self.dr_config.enable_motor_mismatch:
            safe = apply_motor_mismatch(safe, self.dr_config, self._rng)

        v_cmd = float(safe[0])
        omega_cmd = float(safe[1])

        # Wheel slip reduces the effective commanded velocity.
        if self.dr_config.enable_wheel_slip:
            v_cmd, omega_cmd = apply_wheel_slip(v_cmd, omega_cmd, self.dr_config, self._rng)

        prev_distance = distance(self._state[:2], self._goal)

        # Forward kinematics integration (Chapter 5 model).
        self._state = step_pose(self._state, v_cmd, omega_cmd, self.robot.dt)
        self._v = v_cmd
        self._omega = omega_cmd
        self._step_count += 1

        new_distance = distance(self._state[:2], self._goal)
        reached = new_distance < self.env_config.goal_reach_threshold
        collided = self._is_collision()

        reward, terms = compute_reward(
            prev_distance=prev_distance,
            new_distance=new_distance,
            reached=reached,
            collided=collided,
            action=safe,
            prev_action=self._prev_action,
            config=self.reward_config,
        )
        self._prev_action = safe.copy()

        terminated = reached or collided
        truncated = self._step_count >= self.env_config.max_steps

        if self._renderer is not None:
            self._renderer.record(self._state)

        info = {
            "distance": float(new_distance),
            "reached": bool(reached),
            "collided": bool(collided),
            "reward_terms": terms,
        }
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    def render(self):
        """Render the trajectory if render_mode='matplotlib', else return None."""
        if self._renderer is None:
            return None
        return self._renderer.render()

    def close(self) -> None:
        """Close the renderer figure if one exists."""
        if self._renderer is not None:
            self._renderer.close()