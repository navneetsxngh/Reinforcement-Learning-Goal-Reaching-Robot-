"""ROS 2 safety node: overrides unsafe policy commands before they reach motors.

Subscribes to:
    /cmd_vel        (geometry_msgs/Twist) - policy output to be made safe.
    /emergency_stop (std_msgs/Bool)       - hard stop flag.

Publishes:
    /cmd_vel_safe   (geometry_msgs/Twist) - safe command for the real motors.

Safety layers enforced here, OUTSIDE the learned policy:
    1. Emergency stop latch: when /emergency_stop is True, the command is zeroed
       and stays zeroed until /emergency_stop is False again.
    2. Speed clipping: linear/angular velocity saturated to v_max / omega_max.
    3. Watchdog: if no /cmd_vel arrives within `watchdog_timeout_steps` timer
       ticks, the node publishes zero (safe stop).

Watchdog design (bug fixed): the watchdog is FED only when a command actually
arrives (in on_command), and CHECKED only in the independent timer callback.
Previously the code fed the watchdog and checked it in the same function, so the
idle counter never grew and the watchdog could never trip. Now the two are
separated: arrival resets the idle counter, the timer increments and tests it.

rclpy and the message packages are imported lazily so this module imports without
ROS 2 installed.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..safety import EmergencyStop, Watchdog, safe_command


def _require_rclpy() -> Any:
    """Import rclpy lazily with a clear error if ROS 2 is not installed."""
    try:
        import rclpy  # type: ignore

        return rclpy
    except ImportError as exc:  # pragma: no cover - runtime only
        raise ImportError(
            "rclpy is not installed. ROS 2 is installed via apt/ros2, not pip. "
            "See GUIDE.md for ROS 2 setup."
        ) from exc


class SafetyNode:
    """ROS 2 node that makes policy commands safe for the real robot.

    Attributes:
        cmd_vel_topic: subscribed policy command topic (default "/cmd_vel").
        cmd_vel_safe_topic: published safe command topic (default "/cmd_vel_safe").
        estop_topic: subscribed emergency-stop flag topic (default "/emergency_stop").
        v_max: max absolute linear velocity (m/s).
        omega_max: max absolute angular velocity (rad/s).
        watchdog: Watchdog that trips when commands stop arriving.
    """

    def __init__(
        self,
        cmd_vel_topic: str = "/cmd_vel",
        cmd_vel_safe_topic: str = "/cmd_vel_safe",
        estop_topic: str = "/emergency_stop",
        v_max: float = 0.5,
        omega_max: float = 1.0,
        watchdog_timeout_steps: int = 10,
        control_dt: float = 0.05,
    ) -> None:
        self.cmd_vel_topic = cmd_vel_topic
        self.cmd_vel_safe_topic = cmd_vel_safe_topic
        self.estop_topic = estop_topic
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.control_dt = float(control_dt)
        self.estop = EmergencyStop()
        self.watchdog = Watchdog(timeout_steps=watchdog_timeout_steps)
        # Last received raw command; zero until the first /cmd_vel arrives.
        self._latest_command: np.ndarray = np.zeros(2, dtype=np.float64)
        self._node: Any = None  # rclpy Node, created in init_node()
        self._pub: Any = None  # /cmd_vel_safe publisher
        self._twist_cls: Any = None  # cached Twist message class

    # ----- pure logic (testable without ROS 2) ----------------------------

    def on_command(self, v: float, omega: float) -> None:
        """Store the latest policy command and FEED the watchdog.

        Called by the /cmd_vel subscription. Feeding here (on arrival only) is
        what lets the watchdog time out when commands stop. Do NOT feed the
        watchdog anywhere on the check/publish path.
        """
        self._latest_command = np.array([v, omega], dtype=np.float64)
        self.watchdog.feed()

    def process_command(self, command: np.ndarray) -> np.ndarray:
        """Apply the e-stop and speed clipping to a command. Does NOT touch the watchdog.

        Input: raw policy command [v, omega].
        Output: safe command [v, omega] (zero if the e-stop is latched).

        The watchdog check is intentionally NOT done here; it lives in
        check_and_publish so that feeding (on_command) and checking (timer) stay
        independent. See the module docstring for the bug this fixes.
        """
        return safe_command(command, self.v_max, self.omega_max, self.estop)

    def check_and_publish(self) -> np.ndarray:
        """Timer-tick logic: tick the watchdog, choose the safe command, return it.

        - Tick the watchdog (one step without a guaranteed command).
        - If the watchdog has timed out, the safe command is zero (safe stop).
        - Otherwise, apply the e-stop + clipping to the latest command.
        Returns the safe command [v, omega]; the ROS timer publishes it.
        """
        self.watchdog.tick()
        if self.watchdog.check_timeout():
            safe = np.zeros(2, dtype=np.float64)
        else:
            safe = self.process_command(self._latest_command)
        return safe

    def on_emergency_stop(self, active: bool) -> None:
        """Callback for /emergency_stop. Trigger or reset the e-stop latch."""
        if active:
            self.estop.trigger()
        else:
            self.estop.reset()

    # ----- ROS 2 wiring ----------------------------------------------------

    def init_node(self, node_name: str = "safety_node") -> None:
        """Initialize rclpy, create the node, and wire subscriptions + publisher.

        Creates subscriptions to /cmd_vel and /emergency_stop, a publisher to
        /cmd_vel_safe, and a timer that runs check_and_publish every control_dt
        seconds and publishes the result. Called at runtime on a ROS 2 machine.
        """
        rclpy = _require_rclpy()
        from geometry_msgs.msg import Twist  # type: ignore
        from std_msgs.msg import Bool  # type: ignore

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        self._twist_cls = Twist

        self._node.create_subscription(Twist, self.cmd_vel_topic, self._cmd_cb, 10)
        self._node.create_subscription(Bool, self.estop_topic, self._estop_cb, 10)
        self._pub = self._node.create_publisher(Twist, self.cmd_vel_safe_topic, 10)
        # Watchdog + publish timer: independent of command arrivals.
        self._node.create_timer(self.control_dt, self._timer_cb)

    def _cmd_cb(self, msg: Any) -> None:
        """Parse a Twist policy command and feed the watchdog (command arrived)."""
        self.on_command(v=float(msg.linear.x), omega=float(msg.angular.z))

    def _estop_cb(self, msg: Any) -> None:
        """Parse a Bool emergency-stop message and update the latch."""
        self.on_emergency_stop(bool(msg.data))

    def _timer_cb(self) -> None:
        """Timer tick: compute the safe command and publish it to /cmd_vel_safe."""
        if self._pub is None:
            return
        safe = self.check_and_publish()
        twist = self._twist_cls()
        twist.linear.x = float(safe[0])
        twist.angular.z = float(safe[1])
        self._pub.publish(twist)

    def spin(self) -> None:
        """Block and process ROS 2 callbacks until the node is shut down."""
        if self._node is None:
            raise RuntimeError("call init_node() before spin()")
        rclpy = _require_rclpy()
        rclpy.spin(self._node)