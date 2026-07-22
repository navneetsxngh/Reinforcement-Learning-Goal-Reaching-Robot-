"""PyBullet version of the goal-reaching environment.

Same Gymnasium API and the SAME observation/action spaces as
src.environment.GoalReachingEnv, so a PPO policy trained on the analytical env can
be retrained or evaluated here without code changes. The difference is that the
robot's motion comes from PyBullet rigid-body physics instead of the Chapter 5
integration formula.

PyBullet is imported lazily (only when the physics server connects on the first
reset), so this module can be imported and unit-tested without pybullet installed.

Robot model: assets/amr4wd_research_platform.urdf, the same four-wheel AMR used
by Isaac Sim. The RL action
[linear_velocity, angular_velocity] is converted to wheel angular velocities with
src.kinematics.body_to_wheel and applied as velocity-control targets on those
joints.

Safety stays OUTSIDE the policy: src.safety.safe_command clips speed and applies
the emergency stop before the action reaches the wheels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import (
    DomainRandomizationConfig,
    EnvConfig,
    PyBulletConfig,
    RewardConfig,
)
from .domain_randomization import (
    ActionDelayBuffer,
    apply_motor_mismatch,
    apply_sensor_noise,
    apply_wheel_slip,
)
from .geometry import distance
from .kinematics import RobotParams, body_to_wheel
from .observations import ObservationContext, build_observation
from .rewards import compute_reward
from .safety import EmergencyStop, safe_command


def _require_pybullet() -> Any:
    """Import pybullet lazily with a clear error if it is not installed.

    Returns the pybullet module. Raises ImportError with install instructions.
    Keeping this lazy means `from src.pybullet_environment import ...` works for
    tests and notebook inspection even on machines without pybullet.
    """
    try:
        import pybullet as p  # type: ignore

        return p
    except ImportError as exc:  # pragma: no cover - exercised at runtime only
        raise ImportError(
            "pybullet is not installed. Install it with: pip install pybullet"
        ) from exc


class PyBulletGoalEnv(gym.Env):
    """Gymnasium environment for goal reaching using PyBullet physics.

    Mirrors GoalReachingEnv observation/action spaces for policy portability.
    Physics connects only on the first reset() (DIRECT/headless by default, or
    p.GUI when render_mode="human"). The robot URDF must exist at
    config.urdf_path before reset is called.

    Args:
        env_config: EnvConfig (arena size, step limit, thresholds).
        reward_config: RewardConfig (reward weights).
        pybullet_config: PyBulletConfig (urdf path, time step, gravity).
        dr_config: optional DomainRandomizationConfig (all disabled by default).
        robot_params: optional RobotParams; defaults to kinematics.RobotParams().
        render_mode: None (headless DIRECT) or "human" (pybullet GUI).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        env_config: EnvConfig | None = None,
        reward_config: RewardConfig | None = None,
        pybullet_config: PyBulletConfig | None = None,
        dr_config: DomainRandomizationConfig | None = None,
        robot_params: RobotParams | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.env_config = env_config or EnvConfig()
        self.reward_config = reward_config or RewardConfig()
        self.pybullet_config = pybullet_config or PyBulletConfig()
        self.dr_config = dr_config or DomainRandomizationConfig()
        self.robot = robot_params or RobotParams()
        if render_mode not in (None, "human"):
            raise ValueError(f"unsupported render_mode: {render_mode}")
        self.render_mode = render_mode

        # Same spaces as GoalReachingEnv so a trained policy transfers.
        self.action_space = spaces.Box(
            low=np.array([-self.robot.v_max, -self.robot.omega_max], dtype=np.float32),
            high=np.array([self.robot.v_max, self.robot.omega_max], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        # Shared observation builder (identical to the analytical env + ROS node).
        self._obs_context = ObservationContext(
            arena_width=self.env_config.arena_width,
            arena_height=self.env_config.arena_height,
            v_max=self.robot.v_max,
            omega_max=self.robot.omega_max,
        )

        # PyBullet state, filled in on first reset.
        self._p: Any = None  # pybullet module
        self._client: int | None = None  # physics client id
        self._robot_id: int | None = None  # loaded robot body id
        self._plane_id: int | None = None  # ground plane body id
        self._wall_ids: list[int] = []  # arena wall body ids (for collision checks)
        self._left_joints: list[int] = []
        self._right_joints: list[int] = []
        self._connected: bool = False

        # Episode / motion state.
        self.estop = EmergencyStop()
        self._delay_buffer = ActionDelayBuffer(self.dr_config.action_delay_steps)
        self._rng: np.random.Generator = np.random.default_rng(self.env_config.seed)
        self._state: np.ndarray = np.zeros(3, dtype=np.float64)  # [x, y, theta]
        self._goal: np.ndarray = np.zeros(2, dtype=np.float64)
        self._v: float = 0.0  # body-frame linear velocity (m/s)
        self._omega: float = 0.0  # body angular velocity (rad/s)
        self._step_count: int = 0
        self._prev_action: np.ndarray | None = None

    # ----- physics setup ---------------------------------------------------

    def _connect_physics(self) -> None:
        """Connect to pybullet, create the ground plane, walls, and load the URDF.

        Called once on the first reset. After this the physics client stays open
        until close(). The URDF file must already exist at urdf_path.
        """
        p = _require_pybullet()
        self._p = p
        connection_mode = p.DIRECT if self.render_mode != "human" else p.GUI
        self._client = p.connect(connection_mode)
        p.setTimeStep(self.pybullet_config.time_step, physicsClientId=self._client)
        p.setGravity(0.0, 0.0, self.pybullet_config.gravity, physicsClientId=self._client)

        # Ground plane: an infinite plane at z=0. createCollisionShape with
        # GEOM_PLANE uses plane normal [0,0,1]. No visual mesh needed for DIRECT.
        plane_collision = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self._client)
        self._plane_id = p.createMultiBody(0, plane_collision, physicsClientId=self._client)

        # Arena boundary walls (four thin boxes around the arena rectangle).
        # Arena spans x in [0, W], y in [0, H]. Walls keep the robot inside.
        self._wall_ids = self._create_walls(p)

        # Load the robot URDF at the origin; reset() teleports it to the start.
        urdf_path = Path(self.pybullet_config.urdf_path)
        if not urdf_path.is_absolute():
            # Resolve relative to the current working directory (project root).
            urdf_path = Path.cwd() / urdf_path
        if not urdf_path.exists():
            raise FileNotFoundError(
                f"robot URDF not found at {urdf_path}. "
                "The canonical AMR4WD URDF should be checked into assets/."
            )
        self._robot_id = p.loadURDF(
            str(urdf_path),
            basePosition=[0.0, 0.0, 0.23],
            physicsClientId=self._client,
        )

        # Locate the wheel joints by name so we can drive them with velocity control.
        self._left_joints, self._right_joints = self._find_wheel_joints(p)

        # Optional friction randomization: vary wheel lateral friction per episode.
        if self.dr_config.enable_friction_variation:
            self._apply_friction_variation(p)

        # Number of physics sub-steps per env step. One env step covers robot.dt
        # seconds; the physics engine advances pybullet_config.time_step seconds
        # per sub-step, so we step the engine ceil(robot.dt / time_step) times.
        self._substeps = max(1, int(round(self.robot.dt / self.pybullet_config.time_step)))
        self._connected = True

    def _create_walls(self, p: Any) -> list[int]:
        """Create four thin box walls around the arena and return their body ids.

        Walls are static (mass 0). Only the robot collides with them; contacts
        with these ids count as wall collisions in _is_collision.
        """
        w = float(self.env_config.arena_width)
        h = float(self.env_config.arena_height)
        thickness = 0.05  # meters
        height = 0.2  # wall height (visual/physics, robot stays on floor)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[thickness / 2, thickness / 2, height / 2],
                                     physicsClientId=self._client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[thickness / 2, thickness / 2, height / 2],
                                  rgbaColor=[0.6, 0.6, 0.6, 1.0], physicsClientId=self._client)

        # Each wall: center, half-extents (full length along one axis).
        # Use separate collision/visual shapes per wall so lengths differ.
        walls: list[int] = []
        # Top and bottom walls (span the full width along x).
        for y_center in (0.0, h):
            c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[w / 2 + thickness, thickness / 2, height / 2],
                                       physicsClientId=self._client)
            v = p.createVisualShape(p.GEOM_BOX, halfExtents=[w / 2 + thickness, thickness / 2, height / 2],
                                    rgbaColor=[0.6, 0.6, 0.6, 1.0], physicsClientId=self._client)
            walls.append(p.createMultiBody(0, c, v, basePosition=[w / 2, y_center, height / 2],
                                           physicsClientId=self._client))
        # Left and right walls (span the full height along y).
        for x_center in (0.0, w):
            c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[thickness / 2, h / 2 + thickness, height / 2],
                                       physicsClientId=self._client)
            v = p.createVisualShape(p.GEOM_BOX, halfExtents=[thickness / 2, h / 2 + thickness, height / 2],
                                    rgbaColor=[0.6, 0.6, 0.6, 1.0], physicsClientId=self._client)
            walls.append(p.createMultiBody(0, c, v, basePosition=[x_center, h / 2, height / 2],
                                           physicsClientId=self._client))
        return walls

    def _find_wheel_joints(self, p: Any) -> tuple[list[int], list[int]]:
        """Find all four AMR wheel-joint indices by exact URDF names.

        PyBullet numbers joints in URDF order; we match by name so the URDF layout
        can change without breaking this env.
        """
        n_joints = p.getNumJoints(self._robot_id, physicsClientId=self._client)
        joint_ids: dict[str, int] = {}
        for j in range(n_joints):
            info = p.getJointInfo(self._robot_id, j, physicsClientId=self._client)
            name = info[1].decode("utf-8")
            joint_ids[name] = j
        left_names = ("front_left_wheel_joint", "rear_left_wheel_joint")
        right_names = ("front_right_wheel_joint", "rear_right_wheel_joint")
        missing = [name for name in (*left_names, *right_names) if name not in joint_ids]
        if missing:
            raise RuntimeError(
                f"AMR4WD URDF is missing wheel joints: {missing}"
            )
        return [joint_ids[name] for name in left_names], [joint_ids[name] for name in right_names]

    def _apply_friction_variation(self, p: Any) -> None:
        """Randomize wheel lateral friction for domain randomization.

        Uses dr_config.friction_range to scale the nominal friction up or down.
        Called once per episode on reset if enable_friction_variation is True.
        """
        if not self.dr_config.enable_friction_variation:
            return
        scale = 1.0 + float(self._rng.uniform(-self.dr_config.friction_range,
                                              self.dr_config.friction_range))
        lateral_friction = max(0.05, scale)  # keep friction physically sane
        for joint in (*self._left_joints, *self._right_joints):
            p.changeDynamics(
                self._robot_id, joint,
                lateralFriction=lateral_friction,
                physicsClientId=self._client,
            )

    # ----- helpers ---------------------------------------------------------

    def _sample_position(self) -> np.ndarray:
        """Sample a random (x, y) position uniformly inside the arena."""
        x = self._rng.uniform(0.1, self.env_config.arena_width - 0.1)
        y = self._rng.uniform(0.1, self.env_config.arena_height - 0.1)
        return np.array([x, y], dtype=np.float64)

    def _reset_robot_pose(self, p: Any) -> None:
        """Teleport the robot to self._state and zero its joint velocities."""
        x, y, theta = float(self._state[0]), float(self._state[1]), float(self._state[2])
        # PyBullet uses a quaternion for orientation; yaw about z = theta.
        orn = p.getQuaternionFromEuler([0.0, 0.0, theta])
        p.resetBasePositionAndOrientation(
            self._robot_id, [x, y, 0.23], orn, physicsClientId=self._client
        )
        # Stop the wheels so the episode starts from rest.
        for joint in (*self._left_joints, *self._right_joints):
            p.setJointMotorControl2(
                self._robot_id, joint, p.VELOCITY_CONTROL, targetVelocity=0.0,
                force=0.0, physicsClientId=self._client,
            )
        # Clear residual base velocity.
        p.resetBaseVelocity(self._robot_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                            physicsClientId=self._client)

    def _read_state_from_physics(self, p: Any) -> None:
        """Read the robot pose and body velocities from PyBullet into self._state.

        Body-frame linear velocity = projection of world velocity onto the heading.
        Angular velocity = yaw rate (world angular z). This matches the analytic
        env's notion of [v, omega].
        """
        pos, orn = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=self._client)
        euler = p.getEulerFromQuaternion(orn)
        lin_vel, ang_vel = p.getBaseVelocity(self._robot_id, physicsClientId=self._client)
        theta = float(euler[2])
        vx, vy = float(lin_vel[0]), float(lin_vel[1])
        v_body = vx * np.cos(theta) + vy * np.sin(theta)
        omega = float(ang_vel[2])
        self._state = np.array([float(pos[0]), float(pos[1]), theta], dtype=np.float64)
        self._v = float(v_body)
        self._omega = float(omega)

    def _is_collision(self, p: Any) -> bool:
        """True if the robot is in contact with any arena wall this step.

        Only contacts with wall bodies count; touching the ground plane or the
        robot's own links does not. Also falls back to the arena-box test so a
        fast robot that tunnels through a wall is still caught.
        """
        contact_points = p.getContactPoints(self._robot_id, physicsClientId=self._client)
        wall_set = set(self._wall_ids)
        for cp in contact_points:
            other = cp[2]  # body B index in the contact tuple
            if other in wall_set:
                return True
        # Fallback: out-of-bounds means the robot escaped the arena.
        x, y = self._state[0], self._state[1]
        if x < 0.0 or x > self.env_config.arena_width or y < 0.0 or y > self.env_config.arena_height:
            return True
        return False

    def _get_obs(self) -> np.ndarray:
        """Build the same normalized observation vector as GoalReachingEnv."""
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

    # ----- Gymnasium API ---------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the PyBullet episode. Connects physics on the first call.

        Samples a non-colliding start pose and goal (respecting
        start_goal_min_distance), teleports the robot, zeros the wheels, and
        optionally re-randomizes friction. Returns (observation, info).
        """
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed if seed is not None else self.env_config.seed)
        if not self._connected:
            self._connect_physics()
        p = self._p

        self._step_count = 0
        self._prev_action = None
        self._v = 0.0
        self._omega = 0.0
        self.estop.reset()
        self._delay_buffer = ActionDelayBuffer(self.dr_config.action_delay_steps)

        if self.dr_config.enable_friction_variation:
            self._apply_friction_variation(p)

        # Sample start and goal with a minimum separation.
        self._state = np.append(self._sample_position(), self._rng.uniform(-np.pi, np.pi))
        self._goal = self._sample_position()
        attempts = 0
        while distance(self._state[:2], self._goal) < self.env_config.start_goal_min_distance:
            self._goal = self._sample_position()
            attempts += 1
            if attempts > 1000:
                break  # avoid infinite loop in tiny arenas

        self._reset_robot_pose(p)
        # One no-op physics step so contact/pose settles before we read the obs.
        p.stepSimulation(physicsClientId=self._client)
        self._read_state_from_physics(p)

        info = {"start": self._state[:2].copy(), "goal": self._goal.copy()}
        return self._get_obs(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one action and advance the PyBullet simulation by robot.dt seconds.

        Pipeline (mirrors GoalReachingEnv, then physics):
            1. Safety: safe_command clips speed and applies the e-stop (outside policy).
            2. Domain randomization: action delay, motor mismatch, wheel slip.
            3. Inverse kinematics: body [v, omega] -> wheel angular velocities.
            4. PyBullet: set wheel velocity-control targets and step the engine.
            5. Read pose/velocity, compute reward, decide termination.

        Returns: (observation, reward, terminated, truncated, info).
        """
        if not self._connected:
            raise RuntimeError("reset() must be called before step().")
        p = self._p

        action_arr = np.asarray(action, dtype=np.float64).ravel()
        if action_arr.size != 2:
            raise ValueError(f"action must have 2 elements, got {action_arr.size}")

        # 1. Safety layer first (outside the learned policy).
        safe = safe_command(action_arr, self.robot.v_max, self.robot.omega_max, self.estop)

        # 2. Domain randomization on the commanded action.
        if self.dr_config.enable_action_delay:
            safe = self._delay_buffer.get(safe)
        if self.dr_config.enable_motor_mismatch:
            safe = apply_motor_mismatch(safe, self.dr_config, self._rng)
        v_cmd = float(safe[0])
        omega_cmd = float(safe[1])
        if self.dr_config.enable_wheel_slip:
            v_cmd, omega_cmd = apply_wheel_slip(v_cmd, omega_cmd, self.dr_config, self._rng)

        prev_distance = distance(self._state[:2], self._goal)

        # 3. Inverse kinematics: convert [v, omega] to wheel angular velocities.
        w_left, w_right = body_to_wheel(v_cmd, omega_cmd, self.robot.r, self.robot.L)

        # 4. Drive the wheels with velocity control and step the simulator.
        for joint in self._left_joints:
            p.setJointMotorControl2(
                self._robot_id, joint, p.VELOCITY_CONTROL,
                targetVelocity=w_left, force=18.0, physicsClientId=self._client,
            )
        for joint in self._right_joints:
            p.setJointMotorControl2(
                self._robot_id, joint, p.VELOCITY_CONTROL,
                targetVelocity=w_right, force=18.0, physicsClientId=self._client,
            )
        for _ in range(self._substeps):
            p.stepSimulation(physicsClientId=self._client)

        # 5. Read the resulting pose and velocities from physics.
        self._read_state_from_physics(p)
        self._step_count += 1

        new_distance = distance(self._state[:2], self._goal)
        reached = new_distance < self.env_config.goal_reach_threshold
        collided = self._is_collision(p)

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

        # On collision or goal, stop the wheels so the episode ends cleanly.
        if terminated:
            for joint in (*self._left_joints, *self._right_joints):
                p.setJointMotorControl2(
                    self._robot_id, joint, p.VELOCITY_CONTROL, targetVelocity=0.0,
                    force=0.0, physicsClientId=self._client,
                )

        info = {
            "distance": float(new_distance),
            "reached": bool(reached),
            "collided": bool(collided),
            "reward_terms": terms,
        }
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        """Disconnect from the pybullet physics server if connected."""
        if self._p is not None and self._client is not None:
            try:
                self._p.disconnect(physicsClientId=self._client)
            finally:
                self._client = None
                self._p = None
                self._connected = False
                self._robot_id = None
                self._plane_id = None
                self._wall_ids = []
