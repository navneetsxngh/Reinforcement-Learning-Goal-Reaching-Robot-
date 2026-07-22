"""ROS 2 policy node: runs the trained RL policy and publishes velocity commands.

Subscribes to:
    /odom           (nav_msgs/Odometry)      - robot pose + twist.
    /goal_pose      (geometry_msgs/PoseStamped) - goal position.
    /scan           (sensor_msgs/LaserScan)  - obstacle ranges.
    /emergency_stop (std_msgs/Bool)          - hard stop flag.

Publishes:
    /cmd_vel        (geometry_msgs/Twist)    - policy velocity command [v, omega].

The safety node (safety_node.py) sits between /cmd_vel and the real motors, so
this node never bypasses clipping or the e-stop. It does, however, short-circuit
to a zero command when /emergency_stop is True, so the robot stops even before
the safety node republishes.

For the educational planar SB3 policy, observation is built with
``src.observations``. For the verified Isaac RSL-RL policy, this module uses the
separate exact Isaac contract. Both backends ultimately produce a physical body
twist ``[linear_velocity_mps, angular_velocity_radps]`` for ``/cmd_vel``.

rclpy and the message packages are imported lazily so this file imports without
ROS 2 installed (useful for tests and notebook inspection).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import EnvConfig, RobotParams
from ..observations import ObservationContext, build_observation
from ..isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    DEFAULT_AMR4WD_POLICY_CONTRACT,
    build_amr4wd_navigation_observation,
    normalized_action_to_body_twist,
    validate_exported_policy_metadata,
)


def _require_rclpy() -> Any:
    """Import rclpy lazily with a clear error if ROS 2 is not installed.

    ROS 2 is installed via apt/ros2, not pip. Returns the rclpy module.
    """
    try:
        import rclpy  # type: ignore

        return rclpy
    except ImportError as exc:  # pragma: no cover - runtime only
        raise ImportError(
            "rclpy is not installed. ROS 2 is installed via apt/ros2, not pip. "
            "See GUIDE.md for ROS 2 setup."
        ) from exc


def _yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    """Convert a quaternion to a yaw angle (rotation about z) in radians.

    Uses the standard 3-2-1 extraction. ROS uses (x, y, z, w) quaternion ordering.
    """
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(np.arctan2(siny_cosp, cosy_cosp))


class PolicyNode:
    """ROS 2 node that runs the trained PPO policy.

    Attributes:
        odom_topic: topic receiving robot odometry (default "/odom").
        goal_topic: topic receiving the goal pose (default "/goal_pose").
        cmd_vel_topic: topic the node publishes velocity commands to (default "/cmd_vel").
        estop_topic: topic receiving emergency-stop flags (default "/emergency_stop").
        model: loaded SB3 model or TorchScript Isaac RSL-RL actor.
        obs_context: ObservationContext scaling the observation (arena + velocity limits).
    """

    def __init__(
        self,
        odom_topic: str = "/odom",
        goal_topic: str = "/goal_pose",
        cmd_vel_topic: str = "/cmd_vel",
        estop_topic: str = "/emergency_stop",
        scan_topic: str = "/scan",
        env_config: EnvConfig | None = None,
        robot_params: RobotParams | None = None,
        control_dt: float = 0.05,
    ) -> None:
        self.odom_topic = odom_topic
        self.goal_topic = goal_topic
        self.cmd_vel_topic = cmd_vel_topic
        self.estop_topic = estop_topic
        self.scan_topic = scan_topic
        self.control_dt = float(control_dt)

        env_config = env_config or EnvConfig()
        robot_params = robot_params or RobotParams()
        self.obs_context = ObservationContext(
            arena_width=env_config.arena_width,
            arena_height=env_config.arena_height,
            v_max=robot_params.v_max,
            omega_max=robot_params.omega_max,
        )

        self.model: Any = None
        self.model_backend: str | None = None
        self.policy_metadata: dict[str, object] | None = None
        self.action_contract_version = ACTION_CONTRACT_VERSION
        # Latest robot state from /odom: [x, y, theta] plus body velocities.
        self._latest_odom: np.ndarray = np.zeros(3, dtype=np.float64)
        self._v: float = 0.0
        self._omega: float = 0.0
        self._latest_goal: np.ndarray = np.zeros(2, dtype=np.float64)
        self._normalized_ranges = np.ones(
            DEFAULT_AMR4WD_POLICY_CONTRACT.range_count, dtype=np.float64
        )
        self._estop_active: bool = False
        self._node: Any = None  # rclpy Node, created in init_node()
        self._pub: Any = None  # /cmd_vel publisher
        self._twist_cls: Any = None  # cached Twist message class

    def load_model(self, model_path: str) -> None:
        """Load SB3 ``.zip`` or exported Isaac RSL-RL TorchScript ``.pt``.

        Isaac actor outputs follow ``ACTION_CONTRACT_VERSION``: normalized body
        ``[linear_velocity, angular_velocity]``. They are scaled to physical SI
        units before publication, exactly once, by the deployment contract.
        """
        from pathlib import Path

        suffix = Path(model_path).suffix.lower()
        if suffix == ".pt":
            import torch

            policy_metadata = validate_exported_policy_metadata(model_path)
            expected_dt = float(policy_metadata["control_dt_s"])
            if not np.isclose(self.control_dt, expected_dt, atol=1.0e-9, rtol=0.0):
                raise ValueError(
                    f"policy control_dt mismatch: expected {expected_dt}, received {self.control_dt}"
                )
            self.model = torch.jit.load(model_path, map_location="cpu").eval()
            self.model_backend = "isaac_rsl_torchscript"
            self.policy_metadata = policy_metadata
        else:
            from stable_baselines3 import PPO

            self.model = PPO.load(model_path)
            self.model_backend = "sb3"

    def build_observation(self) -> np.ndarray:
        """Build the normalized observation from the latest odom and goal.

        Uses the shared build_observation so the observation is identical to the
        Gymnasium and PyBullet environments (no copy-paste drift).
        """
        return build_observation(
            state=self._latest_odom,
            goal=self._latest_goal,
            linear_velocity=self._v,
            angular_velocity=self._omega,
            context=self.obs_context,
        )

    def build_isaac_observation(self) -> np.ndarray:
        """Build exact no-noise inference observation for exported Isaac policy."""
        return build_amr4wd_navigation_observation(
            pose_xy_yaw=self._latest_odom,
            goal_xy=self._latest_goal,
            linear_velocity_mps=self._v,
            angular_velocity_radps=self._omega,
            normalized_ranges=self._normalized_ranges,
        )

    def compute_command(self) -> np.ndarray:
        """Run the policy on the current observation and return [v, omega].

        If the emergency stop is active, returns zero immediately so the robot
        halts without waiting for the safety node. The safety node still clips
        and re-checks; this is a belt-and-suspenders early stop.
        """
        if self._estop_active:
            return np.zeros(2, dtype=np.float64)
        if self.model is None:
            raise RuntimeError("call load_model(path) before computing commands")
        if self.model_backend == "isaac_rsl_torchscript":
            import torch

            observation = self.build_isaac_observation()
            with torch.no_grad():
                action = self.model(
                    torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                )
            normalized_action = action.detach().cpu().numpy().ravel()
            return normalized_action_to_body_twist(normalized_action).astype(np.float64)
        obs = self.build_observation()
        action, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64).ravel()

    # ----- ROS 2 callbacks -------------------------------------------------

    def on_odom(self, x: float, y: float, theta: float, v: float, omega: float) -> None:
        """Store the latest odometry. Called by the /odom subscription callback.

        Decoupled from the ROS message type so it can be unit-tested directly:
        pass the parsed (x, y, theta, v, omega) values.
        """
        self._latest_odom = np.array([x, y, theta], dtype=np.float64)
        self._v = float(v)
        self._omega = float(omega)

    def on_goal(self, x: float, y: float) -> None:
        """Store the latest goal (x, y). Called by the /goal_pose subscription."""
        self._latest_goal = np.array([x, y], dtype=np.float64)

    def on_emergency_stop(self, active: bool) -> None:
        """Store the e-stop flag. Called by the /emergency_stop subscription."""
        self._estop_active = bool(active)

    def on_ranges(self, ranges_m: Any) -> None:
        """Store eight front-counter-clockwise ranges normalized to policy limits."""
        values = np.asarray(ranges_m, dtype=np.float64).ravel()
        expected = DEFAULT_AMR4WD_POLICY_CONTRACT.range_count
        if values.size != expected:
            raise ValueError(f"expected {expected} range values, received {values.size}")
        maximum = DEFAULT_AMR4WD_POLICY_CONTRACT.range_sensor_max_m
        values = np.nan_to_num(values, nan=maximum, posinf=maximum, neginf=0.0)
        self._normalized_ranges = np.clip(values / maximum, 0.0, 1.0)

    # ----- ROS 2 wiring ----------------------------------------------------

    def init_node(self, node_name: str = "policy_node") -> None:
        """Initialize rclpy, create the node, and wire subscribers + publisher.

        Creates subscriptions to /odom, /goal_pose, /emergency_stop, a publisher
        to /cmd_vel, and a timer that publishes the policy output every
        control_dt seconds. Called at runtime on a ROS 2 machine.
        """
        rclpy = _require_rclpy()
        from geometry_msgs.msg import PoseStamped, Twist  # type: ignore
        from nav_msgs.msg import Odometry  # type: ignore
        from sensor_msgs.msg import LaserScan  # type: ignore
        from std_msgs.msg import Bool  # type: ignore

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        self._twist_cls = Twist

        # Subscriptions: the lambda adapts each ROS message to a plain callback.
        self._node.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self._node.create_subscription(PoseStamped, self.goal_topic, self._goal_cb, 10)
        self._node.create_subscription(LaserScan, self.scan_topic, self._scan_cb, 10)
        self._node.create_subscription(Bool, self.estop_topic, self._estop_cb, 10)
        # Publisher for policy commands.
        self._pub = self._node.create_publisher(Twist, self.cmd_vel_topic, 10)
        # Control loop timer: publish a command every control_dt seconds.
        self._node.create_timer(self.control_dt, self._timer_cb)

    def _odom_cb(self, msg: Any) -> None:
        """Parse an Odometry message into (x, y, theta, v, omega) and store it."""
        pose = msg.pose.pose
        twist = msg.twist.twist
        theta = _yaw_from_quaternion(
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
        )
        self.on_odom(
            x=float(pose.position.x),
            y=float(pose.position.y),
            theta=theta,
            v=float(twist.linear.x),
            omega=float(twist.angular.z),
        )

    def _goal_cb(self, msg: Any) -> None:
        """Parse a PoseStamped goal message into (x, y) and store it."""
        self.on_goal(x=float(msg.pose.position.x), y=float(msg.pose.position.y))

    def _estop_cb(self, msg: Any) -> None:
        """Parse a Bool emergency-stop message and store the flag."""
        self.on_emergency_stop(bool(msg.data))

    def _scan_cb(self, msg: Any) -> None:
        """Sample LaserScan at eight robot-frame directions."""
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        if ranges.size == 0 or float(msg.angle_increment) == 0.0:
            return
        directions = np.arange(8, dtype=np.float64) * (np.pi / 4.0)
        directions = (directions + np.pi) % (2.0 * np.pi) - np.pi
        indices = np.rint((directions - float(msg.angle_min)) / float(msg.angle_increment)).astype(int)
        indices = np.clip(indices, 0, ranges.size - 1)
        self.on_ranges(ranges[indices])

    def _timer_cb(self) -> None:
        """Control-loop tick: compute a command and publish it as a Twist.

        Skipped safely if no model is loaded yet (avoids crashing the node while
        the policy loads at startup).
        """
        if self.model is None or self._pub is None:
            return
        command = self.compute_command()
        twist = self._twist_cls()
        twist.linear.x = float(command[0])
        twist.angular.z = float(command[1])
        self._pub.publish(twist)

    def spin(self) -> None:
        """Block and process ROS 2 callbacks until the node is shut down."""
        if self._node is None:
            raise RuntimeError("call init_node() before spin()")
        rclpy = _require_rclpy()
        rclpy.spin(self._node)
