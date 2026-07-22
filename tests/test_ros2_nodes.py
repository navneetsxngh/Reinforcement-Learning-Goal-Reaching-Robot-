"""Tests for src.ros2 nodes. Importable without rclpy/ROS 2 installed.

These tests check structure, topic names, observation parity, and the safety
logic (clipping, e-stop, watchdog). They do NOT spin nodes or require rclpy.
"""
import numpy as np
import pytest

from src.isaac_lab.deployment_contract import (
    ACTION_CONTRACT_VERSION,
    DEFAULT_AMR4WD_POLICY_CONTRACT,
)
from src.observations import build_observation
from src.ros2.policy_node import PolicyNode, _yaw_from_quaternion
from src.ros2.safety_node import SafetyNode


def test_policy_node_importable_without_rclpy():
    """PolicyNode can be constructed without ROS 2 installed."""
    node = PolicyNode()
    assert node.odom_topic == "/odom"
    assert node.goal_topic == "/goal_pose"
    assert node.cmd_vel_topic == "/cmd_vel"
    assert node.estop_topic == "/emergency_stop"
    assert node.scan_topic == "/scan"


def test_policy_node_compute_requires_model():
    """compute_command before load_model raises RuntimeError."""
    node = PolicyNode()
    with pytest.raises(RuntimeError):
        node.compute_command()


def test_policy_node_estop_short_circuits_to_zero():
    """An active e-stop makes compute_command return zero without a model."""
    node = PolicyNode()
    node.on_emergency_stop(active=True)
    assert np.allclose(node.compute_command(), np.zeros(2))


def test_policy_node_build_observation_matches_shared_builder():
    """PolicyNode.build_observation is byte-identical to src.observations.build_observation."""
    node = PolicyNode()
    node.on_odom(x=1.0, y=2.0, theta=0.5, v=0.2, omega=-0.3)
    node.on_goal(x=4.0, y=1.0)
    direct = build_observation(
        state=[1.0, 2.0, 0.5], goal=[4.0, 1.0],
        linear_velocity=0.2, angular_velocity=-0.3, context=node.obs_context,
    )
    assert np.allclose(node.build_observation(), direct, atol=1e-6)


def test_policy_node_build_isaac_observation_uses_isaac_contract():
    """Isaac policy input is intentionally separate from educational SB3 input."""
    node = PolicyNode()
    node.on_odom(x=0.0, y=0.0, theta=0.0, v=0.325, omega=1.1)
    node.on_goal(x=2.4, y=0.0)
    node.on_ranges([4.0] * 8)
    assert np.allclose(
        node.build_isaac_observation(),
        [0.3, 0.0, 1.0, 0.325 / 1.2, 1.1 / 2.5, *([1.0] * 8)],
    )


def test_policy_node_normalizes_amr_ranges():
    node = PolicyNode()
    node.on_ranges([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, np.inf, np.nan])
    assert np.allclose(node._normalized_ranges, [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0])


def test_isaac_policy_normalized_action_becomes_physical_body_twist():
    """Isaac normalized output is scaled to SI body velocity exactly once."""
    torch = pytest.importorskip("torch")

    node = PolicyNode()
    node.model = lambda observation: torch.tensor([[0.5, -0.4]], dtype=torch.float32)
    node.model_backend = "isaac_rsl_torchscript"
    command = node.compute_command()
    contract = DEFAULT_AMR4WD_POLICY_CONTRACT
    assert np.allclose(
        command,
        [0.5 * contract.linear_velocity_limit_mps, -0.4 * contract.angular_velocity_limit_radps],
    )
    assert node.action_contract_version == ACTION_CONTRACT_VERSION


def test_isaac_policy_action_is_clipped_before_cmd_vel():
    """Out-of-range actor output cannot exceed physical body-twist limits."""
    torch = pytest.importorskip("torch")

    node = PolicyNode()
    node.model = lambda observation: torch.tensor([[4.0, -3.0]], dtype=torch.float32)
    node.model_backend = "isaac_rsl_torchscript"
    command = node.compute_command()
    contract = DEFAULT_AMR4WD_POLICY_CONTRACT
    assert np.allclose(
        command,
        [contract.linear_velocity_limit_mps, -contract.angular_velocity_limit_radps],
    )


def test_timer_publishes_isaac_body_twist_to_cmd_vel():
    """Isaac policy uses same publishing path as SB3 instead of silent refusal."""
    torch = pytest.importorskip("torch")

    class FakeTwist:
        def __init__(self):
            self.linear = type("Linear", (), {"x": 0.0})()
            self.angular = type("Angular", (), {"z": 0.0})()

    class FakePublisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    node = PolicyNode()
    node.model = lambda observation: torch.tensor([[0.25, 0.2]], dtype=torch.float32)
    node.model_backend = "isaac_rsl_torchscript"
    node._twist_cls = FakeTwist
    node._pub = FakePublisher()
    node._timer_cb()

    assert len(node._pub.messages) == 1
    message = node._pub.messages[0]
    contract = DEFAULT_AMR4WD_POLICY_CONTRACT
    assert np.isclose(message.linear.x, 0.25 * contract.linear_velocity_limit_mps)
    assert np.isclose(message.angular.z, 0.2 * contract.angular_velocity_limit_radps)


def test_isaac_policy_estop_returns_zero_body_twist():
    """Emergency stop still overrides Isaac actor before inference."""
    node = PolicyNode()
    node.model = object()
    node.model_backend = "isaac_rsl_torchscript"
    node.on_emergency_stop(True)
    assert np.array_equal(node.compute_command(), np.zeros(2))


def test_policy_node_on_odom_stores_state_and_velocities():
    """on_odom stores [x, y, theta] and the body velocities."""
    node = PolicyNode()
    node.on_odom(x=1.0, y=2.0, theta=0.5, v=0.2, omega=-0.3)
    assert np.allclose(node._latest_odom, [1.0, 2.0, 0.5])
    assert node._v == 0.2 and node._omega == -0.3


def test_yaw_from_quaternion_identity_and_90deg():
    """Quaternion->yaw gives 0 for identity and +pi/2 for a 90-degree yaw."""
    assert np.isclose(_yaw_from_quaternion(0.0, 0.0, 0.0, 1.0), 0.0)
    yaw = _yaw_from_quaternion(0.0, 0.0, 0.7071, 0.7071)  # ~90 deg about z
    assert np.isclose(yaw, np.pi / 2, atol=1e-3)


def test_safety_node_importable_without_rclpy():
    """SafetyNode can be constructed without ROS 2 installed."""
    node = SafetyNode()
    assert node.cmd_vel_topic == "/cmd_vel"
    assert node.cmd_vel_safe_topic == "/cmd_vel_safe"
    assert node.estop_topic == "/emergency_stop"


def test_safety_node_clips_command():
    """process_command clips an out-of-range action to velocity limits."""
    node = SafetyNode(v_max=0.5, omega_max=1.0)
    out = node.process_command(np.array([2.0, -5.0]))
    assert np.isclose(out[0], 0.5)
    assert np.isclose(out[1], -1.0)


def test_safety_node_estop_zeros_output():
    """An active e-stop makes process_command return zero."""
    node = SafetyNode()
    node.on_emergency_stop(active=True)
    out = node.process_command(np.array([0.4, 0.7]))
    assert np.allclose(out, np.zeros(2))


def test_safety_node_estop_reset_restores_flow():
    """Resetting the e-stop lets commands flow again (clipped)."""
    node = SafetyNode(v_max=0.5, omega_max=1.0)
    node.on_emergency_stop(active=True)
    node.on_emergency_stop(active=False)
    out = node.process_command(np.array([0.3, 0.7]))
    assert np.allclose(out, [0.3, 0.7])


def test_watchdog_times_out_when_no_command_arrives():
    """Watchdog trips after timeout ticks with no on_command feed.

    This is the regression test for the bug where the watchdog was fed and
    checked in the same function, so it could never time out. Now feeding
    happens only in on_command and checking happens in check_and_publish.
    """
    node = SafetyNode(v_max=0.5, omega_max=1.0, watchdog_timeout_steps=3)
    # No command ever arrives. Each timer tick should tick the watchdog.
    safe = node.check_and_publish()  # tick 1 -> since_last=1
    assert not node.watchdog.check_timeout()
    safe = node.check_and_publish()  # tick 2 -> since_last=2
    assert not node.watchdog.check_timeout()
    safe = node.check_and_publish()  # tick 3 -> since_last=3, timeout!
    assert node.watchdog.check_timeout()
    assert np.allclose(safe, np.zeros(2))  # safe stop on timeout


def test_watchdog_resets_on_command_arrival():
    """An arriving command feeds the watchdog and clears the idle counter."""
    node = SafetyNode(v_max=0.5, omega_max=1.0, watchdog_timeout_steps=3)
    node.check_and_publish()  # since_last=1
    node.check_and_publish()  # since_last=2
    node.on_command(v=0.2, omega=0.0)  # feed -> since_last=0
    assert not node.watchdog.check_timeout()
    safe = node.check_and_publish()  # since_last=1, not timed out
    assert not node.watchdog.check_timeout()
    assert np.isclose(safe[0], 0.2)


def test_watchdog_does_not_feed_on_check_path():
    """process_command must NOT feed the watchdog (that was the original bug).

    Calling process_command repeatedly must not reset the idle counter, so the
    watchdog can still time out via the timer path.
    """
    node = SafetyNode(v_max=0.5, omega_max=1.0, watchdog_timeout_steps=3)
    # Repeatedly process commands without any on_command feed.
    for _ in range(5):
        node.process_command(np.array([0.2, 0.0]))
    # No tick either yet; but importantly, process_command did not feed.
    # After timeout ticks with no feed, it must trip.
    for _ in range(3):
        node.check_and_publish()
    assert node.watchdog.check_timeout()
